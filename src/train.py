"""Train fair-price models and compare them with a non-AI comps baseline.

Usage:  python src/train.py
Input:  data/processed/listings_short_term.csv  (from src/prepare.py)
Output: data/processed/split.csv          which listing is train / test
        data/processed/predictions.csv    log-price predictions per listing:
                                          out-of-fold for train, held-out for test
        results/price_metrics.json        test-set metrics for each model
        results/cv_lightgbm.json          hyperparameter search (train set only)
        models/models.pkl                 fitted models

All tuning uses cross-validation on the training set. The test set is
scored once, at the end.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from models import SEED, feature_columns, load_data, make_model, price_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "listings_short_term.csv"
MODEL_NAMES = ["comps_baseline", "ridge", "lightgbm"]


def oof_predict(name, X, y, groups, features, lgb_params, n_splits=5):
    """Out-of-fold predictions: each listing predicted by a model that never saw its host."""
    pred = np.zeros(len(X))
    for f_tr, f_va in GroupKFold(n_splits=n_splits).split(X, y, groups=groups):
        m = make_model(name, features, lgb_params).fit(X.iloc[f_tr], y.iloc[f_tr])
        pred[f_va] = m.predict(X.iloc[f_va])
    return pred


def main():
    df = load_data(DATA)
    features = feature_columns(df)

    # Hold out 20% of HOSTS, so no host appears in both train and test.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, groups=df["host_id"]))
    split = pd.Series("train", index=df.index)
    split.iloc[te_idx] = "test"
    pd.DataFrame({"id": df["id"], "split": split}).to_csv(ROOT / "data" / "processed" / "split.csv", index=False)
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    print(f"train: {len(train)} listings / {train.host_id.nunique()} hosts | "
          f"test: {len(test)} listings / {test.host_id.nunique()} hosts")

    Xtr, ytr, gtr = train[features], train["log_price"], train["host_id"]
    Xte, yte = test[features], test["log_price"]

    # LightGBM: small grid, 5-fold host-grouped CV on the training set only.
    grid = [dict(num_leaves=nl, min_child_samples=mc, learning_rate=lr, n_estimators=ne)
            for nl in (7, 15, 31) for mc in (10, 20, 40) for lr, ne in ((0.03, 600), (0.05, 400))]
    cv_results = []
    for params in grid:
        p = oof_predict("lightgbm", Xtr, ytr, gtr, features, params)
        cv_results.append({**params, "cv_MAE_dollars": round(float(mean_absolute_error(np.exp(ytr), np.exp(p))), 2)})
    cv_results.sort(key=lambda r: r["cv_MAE_dollars"])
    best = {k: v for k, v in cv_results[0].items() if k != "cv_MAE_dollars"}
    print("best LightGBM params (CV on train):", cv_results[0])

    # Out-of-fold predictions on train (used later to set flag thresholds).
    oof = {n: oof_predict(n, Xtr, ytr, gtr, features, best) for n in MODEL_NAMES}
    cv_summary = {n: round(float(mean_absolute_error(np.exp(ytr), np.exp(p))), 2) for n, p in oof.items()}
    print("CV MAE on train ($):", cv_summary)

    # Fit on the full training set, score the test set once.
    models = {n: make_model(n, features, best).fit(Xtr, ytr) for n in MODEL_NAMES}
    test_pred = {n: m.predict(Xte) for n, m in models.items()}
    results = {n: price_metrics(yte, p) for n, p in test_pred.items()}
    print("\nTEST SET:")
    print(pd.DataFrame(results).T.to_string())

    preds = pd.concat([
        pd.DataFrame({"id": train["id"], "split": "train", **{f"pred_{n}": p for n, p in oof.items()}}),
        pd.DataFrame({"id": test["id"], "split": "test", **{f"pred_{n}": p for n, p in test_pred.items()}}),
    ])
    preds.to_csv(ROOT / "data" / "processed" / "predictions.csv", index=False)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    json.dump({"test": results, "cv_mae_train": cv_summary, "n_train": len(train), "n_test": len(test),
               "lightgbm_params": best}, open(ROOT / "results" / "price_metrics.json", "w"), indent=2)
    json.dump(cv_results, open(ROOT / "results" / "cv_lightgbm.json", "w"), indent=2)
    with open(ROOT / "models" / "models.pkl", "wb") as f:
        pickle.dump({"models": models, "features": features}, f)


if __name__ == "__main__":
    main()
