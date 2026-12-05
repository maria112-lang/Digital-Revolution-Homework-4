"""Flag overpriced listings and evaluate the flags with injected overpricing.

Usage:  python src/flag_eval.py
Input:  data/processed/listings_short_term.csv, data/processed/predictions.csv
Output: results/flag_metrics.json, results/flag_metrics.csv,
        results/flagged_test_listings.csv

Overpricing score = log(actual price) - log(predicted fair price).
A score of 0.405 means the listing costs 50% more than the model expects.

There is no ground-truth "overpriced" label, so we create one: in the test
set we raise the price of a random 20% of listings by a known factor and
check whether each method's score singles them out. Because the price is
never a model input, inflating it changes the score by exactly log(factor)
and the predictions do not need to be recomputed.

Flag threshold: the 90th percentile of out-of-fold scores on the TRAINING
set, i.e. about 10% of ordinary listings get flagged. It is chosen without
looking at the test set.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ["comps_baseline", "ridge", "lightgbm"]
FACTORS = [1.2, 1.5, 2.0, 3.0]
SHARE_INFLATED = 0.20
N_REPEATS = 50
FLAG_QUANTILE = 0.90


def main():
    listings = pd.read_csv(ROOT / "data" / "processed" / "listings_short_term.csv")
    preds = pd.read_csv(ROOT / "data" / "processed" / "predictions.csv")
    df = preds.merge(listings[["id", "name", "neighbourhood", "room_type", "bedrooms", "price", "log_price"]], on="id")
    train, test = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)

    thresholds = {n: float(np.quantile(train["log_price"] - train[f"pred_{n}"], FLAG_QUANTILE)) for n in MODEL_NAMES}
    print("flag thresholds (log-price above fair):",
          {n: f"{t:.3f} (= {np.exp(t) - 1:+.0%})" for n, t in thresholds.items()})

    rows = []
    rng = np.random.default_rng(0)
    n_inject = int(round(SHARE_INFLATED * len(test)))
    for factor in FACTORS:
        for rep in range(N_REPEATS):
            y = np.zeros(len(test), dtype=int)
            y[rng.choice(len(test), n_inject, replace=False)] = 1
            observed = test["log_price"] + y * np.log(factor)
            for n in MODEL_NAMES:
                score = observed - test[f"pred_{n}"]
                flag = (score > thresholds[n]).astype(int)
                rows.append({
                    "factor": factor, "rep": rep, "model": n,
                    "PR_AUC": average_precision_score(y, score),
                    "ROC_AUC": roc_auc_score(y, score),
                    "precision": precision_score(y, flag, zero_division=0),
                    "recall": recall_score(y, flag),
                    "false_flag_rate": flag[y == 0].mean(),
                })
    res = pd.DataFrame(rows)
    summary = res.groupby(["factor", "model"]).agg(["mean", "std"]).drop(columns="rep").round(3)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    print(f"\nInjected overpricing on the test set ({n_inject} of {len(test)} listings inflated, "
          f"{N_REPEATS} repeats; PR-AUC of random guessing = {SHARE_INFLATED}):")
    show = summary[["factor", "model", "PR_AUC_mean", "ROC_AUC_mean", "precision_mean", "recall_mean",
                    "false_flag_rate_mean"]]
    print(show.to_string(index=False))

    (ROOT / "results").mkdir(exist_ok=True)
    summary.to_csv(ROOT / "results" / "flag_metrics.csv", index=False)
    json.dump({"thresholds_log": thresholds, "flag_quantile": FLAG_QUANTILE, "share_inflated": SHARE_INFLATED,
               "n_repeats": N_REPEATS, "n_test": len(test), "summary": summary.to_dict(orient="records")},
              open(ROOT / "results" / "flag_metrics.json", "w"), indent=2)

    # Real (un-modified) test listings that the LightGBM tool would flag.
    test = test.assign(fair_price=np.exp(test["pred_lightgbm"]).round(0),
                       score=test["log_price"] - test["pred_lightgbm"])
    flagged = test[test.score > thresholds["lightgbm"]].sort_values("score", ascending=False)
    flagged = flagged.assign(pct_above_fair=((np.exp(flagged.score) - 1) * 100).round(0))
    cols = ["id", "name", "neighbourhood", "room_type", "bedrooms", "price", "fair_price", "pct_above_fair"]
    flagged[cols].to_csv(ROOT / "results" / "flagged_test_listings.csv", index=False)
    print(f"\nLightGBM flags {len(flagged)} of {len(test)} real test listings ({len(flagged) / len(test):.0%}). Top 8:")
    print(flagged[cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
