"""Shared model definitions: the non-AI comps baseline, Ridge and LightGBM."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CATEGORICAL = ["neighbourhood", "room_type", "property_type"]
NON_FEATURES = {"id", "host_id", "name", "price", "log_price"}


class CompsBaseline:
    """Non-AI rule: median price of similar listings in the training data.

    Similar = same neighbourhood, room type and bedrooms (capped at 4).
    Falls back to coarser groups when a group has fewer than `min_n` listings.
    """

    LEVELS = [["neighbourhood", "room_type", "bed_cap"], ["room_type", "bed_cap"], ["room_type"]]

    def __init__(self, min_n: int = 3):
        self.min_n = min_n

    @staticmethod
    def _prep(X):
        X = X.copy()
        X["bed_cap"] = X["bedrooms"].fillna(1).clip(upper=4)
        return X

    def fit(self, X, y_log):
        X = self._prep(X).assign(y=np.asarray(y_log))
        self.tables = []
        for keys in self.LEVELS:
            g = X.groupby(keys)["y"].agg(["median", "size"])
            self.tables.append((keys, g[g["size"] >= self.min_n]["median"]))
        self.global_median = float(np.median(y_log))
        return self

    def predict(self, X):
        X = self._prep(X)
        pred = pd.Series(np.nan, index=X.index)
        for keys, table in self.tables:
            idx = pd.MultiIndex.from_frame(X[keys]) if len(keys) > 1 else X[keys[0]]
            vals = table.reindex(idx).to_numpy()
            pred = pred.fillna(pd.Series(vals, index=X.index))
        return pred.fillna(self.global_median).to_numpy()


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def make_ridge(features):
    numeric = [c for c in features if c not in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", RidgeCV(alphas=np.logspace(-2, 3, 20)))])


def to_lgb(X):
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


class LGBPriceModel:
    """LightGBM wrapper that handles the categorical conversion itself."""

    def __init__(self, **params):
        base = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=SEED, verbose=-1)
        base.update(params)
        self.model = lgb.LGBMRegressor(**base)

    def fit(self, X, y):
        self.categories_ = {c: sorted(X[c].astype(str).unique()) for c in CATEGORICAL}
        self.model.fit(self._prep(X), y)
        return self

    def _prep(self, X):
        X = X.copy()
        for c in CATEGORICAL:
            vals = X[c].astype(str)
            vals = vals.where(vals.isin(self.categories_[c]))  # unseen category -> missing
            X[c] = pd.Categorical(vals, categories=self.categories_[c])
        return X

    def predict(self, X):
        return self.model.predict(self._prep(X))


def make_model(name, features=None, lgb_params=None):
    if name == "comps_baseline":
        return CompsBaseline()
    if name == "ridge":
        return make_ridge(features)
    if name == "lightgbm":
        return LGBPriceModel(**(lgb_params or {}))
    raise ValueError(f"unknown model: {name}")


def price_metrics(y_log_true, y_log_pred):
    p_true, p_pred = np.exp(y_log_true), np.exp(y_log_pred)
    return {
        "MAE_dollars": round(float(mean_absolute_error(p_true, p_pred)), 2),
        "MedAE_dollars": round(float(median_absolute_error(p_true, p_pred)), 2),
        "MAPE_pct": round(float(np.mean(np.abs(p_pred - p_true) / p_true) * 100), 1),
        "R2_log_price": round(float(r2_score(y_log_true, y_log_pred)), 3),
    }


def load_data(path):
    df = pd.read_csv(path)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    return df
