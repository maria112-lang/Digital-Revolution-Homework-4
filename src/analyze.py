"""Failure analysis and the data behind every chart and number on the webpage.

Usage:  python src/analyze.py
Input:  outputs of prepare.py, train.py and flag_eval.py
Output: results/error_breakdown.csv
        results/feature_importance.csv
        docs/data/results.js   (window.RESULTS = {...}, read by docs/index.html)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so pickle finds models.py

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"


def ape(actual, pred_log):
    return np.abs(np.exp(pred_log) - actual) / actual * 100


def breakdown(test, by, label):
    g = test.groupby(by, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "lightgbm_MAPE": g["ape_lightgbm"].mean().round(1),
        "ridge_MAPE": g["ape_ridge"].mean().round(1),
        "comps_MAPE": g["ape_comps_baseline"].mean().round(1),
        "median_price": g["price"].median().round(0),
    }).reset_index().rename(columns={by: "group"})
    out.insert(0, "dimension", label)
    out["group"] = out["group"].astype(str)
    return out


def main():
    listings = pd.read_csv(PROC / "listings_short_term.csv")
    preds = pd.read_csv(PROC / "predictions.csv")
    df = preds.merge(listings, on="id")
    test = df[df.split == "test"].copy()
    for n in ["comps_baseline", "ridge", "lightgbm"]:
        test[f"ape_{n}"] = ape(test["price"], test[f"pred_{n}"])

    test["bedroom_group"] = pd.cut(test["bedrooms"].fillna(1), [-1, 1, 2, 3, 4, 100],
                                   labels=["0-1", "2", "3", "4", "5+"])
    test["price_band"] = pd.cut(test["price"], [0, 150, 300, 600, 1000, 1e6],
                                labels=["<$150", "$150-300", "$300-600", "$600-1000", "$1000+"])
    nb = breakdown(test, "neighbourhood", "Neighbourhood")
    nb = nb[nb.n >= 10].sort_values("lightgbm_MAPE")
    err = pd.concat([
        breakdown(test, "bedroom_group", "Bedrooms"),
        breakdown(test, "room_type", "Room type"),
        breakdown(test, "price_band", "Actual price"),
        nb,
    ])
    err.to_csv(RES / "error_breakdown.csv", index=False)
    print(err.to_string(index=False))

    # LightGBM feature importance (total gain), normalised to 100%.
    bundle = pickle.load(open(ROOT / "models" / "models.pkl", "rb"))
    booster = bundle["models"]["lightgbm"].model.booster_
    imp = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
    imp = (imp / imp.sum() * 100).sort_values(ascending=False).round(1)
    imp.rename("gain_pct").to_csv(RES / "feature_importance.csv", index_label="feature")
    print("\nTop features:\n", imp.head(10).to_string())

    price = json.load(open(RES / "price_metrics.json"))
    flag = json.load(open(RES / "flag_metrics.json"))
    flagged = pd.read_csv(RES / "flagged_test_listings.csv")

    thr = flag["thresholds_log"]["lightgbm"]
    scatter = test.assign(fair=np.exp(test.pred_lightgbm).round(0),
                          flagged=(test.log_price - test.pred_lightgbm > thr).astype(int))
    results = {
        "data": {"snapshot": "2026-09-19", "raw_listings": 4368, "priced": 3486,
                 "short_term": int(len(listings)), "n_train": price["n_train"], "n_test": price["n_test"],
                 "test_hosts": int(test.host_id.nunique()), "neighbourhoods": int(listings.neighbourhood.nunique()),
                 "median_price": float(listings.price.median())},
        "price_metrics": price["test"],
        "cv_mae": price["cv_mae_train"],
        "lightgbm_params": price["lightgbm_params"],
        "thresholds_pct": {k: round((np.exp(v) - 1) * 100) for k, v in flag["thresholds_log"].items()},
        "flag_summary": flag["summary"],
        "flag_settings": {k: flag[k] for k in ["flag_quantile", "share_inflated", "n_repeats", "n_test"]},
        "n_flagged_real": int(len(flagged)),
        "flagged_top": flagged.head(10).to_dict(orient="records"),
        "error_breakdown": err.to_dict(orient="records"),
        "importance": [{"feature": k, "gain_pct": float(v)} for k, v in imp.head(12).items()],
        "scatter": scatter[["name", "neighbourhood", "room_type", "bedrooms", "price", "fair", "flagged"]]
                   .to_dict(orient="records"),
    }
    out = ROOT / "docs" / "data" / "results.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.RESULTS = " + json.dumps(results, ensure_ascii=False, default=float) + ";\n",
                   encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
