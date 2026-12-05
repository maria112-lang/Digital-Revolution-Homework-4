"""Check whether June -> September price changes could serve as an "overpriced" label.

Usage:  python src/snapshot_check.py
Input:  data/raw/listings_2026-06-15.csv.gz, data/raw/listings_2026-09-19.csv.gz
Output: results/snapshot_check.json

Finding: about half of listings dropped their price by 10%+ between snapshots
and about a quarter raised it, which reflects seasonal and dynamic pricing,
not hosts correcting overpricing. So it was NOT used as ground truth.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    d = pd.read_csv(ROOT / "data" / "raw" / name, usecols=["id", "price"])
    d["price"] = pd.to_numeric(d["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    return d


def main():
    jun, sep = load("listings_2026-06-15.csv.gz"), load("listings_2026-09-19.csv.gz")
    both = jun.merge(sep, on="id", suffixes=("_jun", "_sep")).dropna()
    ratio = both.price_sep / both.price_jun
    out = {
        "listings_in_both_with_price": len(both),
        "dropped_10pct_or_more": int((ratio <= 0.9).sum()),
        "raised_10pct_or_more": int((ratio >= 1.1).sum()),
        "unchanged": int((ratio == 1).sum()),
    }
    out["share_dropped"] = round(out["dropped_10pct_or_more"] / len(both), 3)
    out["share_raised"] = round(out["raised_10pct_or_more"] / len(both), 3)
    print(json.dumps(out, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "snapshot_check.json", "w"), indent=2)


if __name__ == "__main__":
    main()
