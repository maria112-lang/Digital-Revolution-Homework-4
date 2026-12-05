"""The tool must give the same fair price as the model that was evaluated.

Every test-set listing is rebuilt from the raw data as a tool input; its fair
price must match the held-out prediction in data/processed/predictions.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flag_tool import InvalidListing, flag_listing  # noqa: E402

REVIEWS = ["rating", "accuracy", "cleanliness", "checkin", "communication", "location"]


def tool_input(r):
    num = lambda v: None if pd.isna(v) else float(v)  # noqa: E731
    checkin = pd.to_datetime(r.price_quote_checkin_date, errors="coerce")
    checkout = pd.to_datetime(r.price_quote_checkout_date, errors="coerce")
    listing = {
        "price": float(str(r.price).replace("$", "").replace(",", "")),
        "neighbourhood": r.neighbourhood_cleansed, "room_type": r.room_type, "property_type": r.property_type,
        "accommodates": num(r.accommodates), "bedrooms": num(r.bedrooms), "bathrooms_text": r.bathrooms_text,
        "latitude": num(r.latitude), "longitude": num(r.longitude), "beds": num(r.beds),
        "minimum_nights": num(r.minimum_nights), "host_listings_count": num(r.calculated_host_listings_count),
        "host_years": num(r.hosts_time_as_host_years),
        "quote_month": None if pd.isna(checkin) else checkin.month,
        "quote_nights": None if pd.isna(checkin) or pd.isna(checkout) else (checkout - checkin).days,
        "amenities": json.loads(r.amenities) if isinstance(r.amenities, str) else [],
        "review_scores": {k: num(r[f"review_scores_{k}"]) for k in REVIEWS if not pd.isna(r[f"review_scores_{k}"])},
    }
    if not pd.isna(r.instant_bookable):
        listing["instant_bookable"] = r.instant_bookable == "t"
    if not pd.isna(r.host_is_superhost):
        listing["host_is_superhost"] = r.host_is_superhost == "t"
    return {k: v for k, v in listing.items() if v is not None}


def test_tool_matches_evaluated_model_on_test_set():
    preds = pd.read_csv(ROOT / "data" / "processed" / "predictions.csv")
    test = preds[preds.split == "test"].set_index("id")
    raw = pd.read_csv(ROOT / "data" / "raw" / "listings_2026-09-19.csv.gz")
    raw = raw[raw.id.isin(test.index)]
    diffs = []
    for _, r in raw.iterrows():
        try:
            fair = flag_listing(tool_input(r))["fair_price"]
        except InvalidListing:
            continue  # e.g. unreadable bathrooms text: the tool refuses instead of guessing
        diffs.append(abs(fair / np.exp(test.loc[r.id, "pred_lightgbm"]) - 1))
    assert len(diffs) > 450
    assert max(diffs) < 0.001, f"max relative difference {max(diffs):.4f}"
