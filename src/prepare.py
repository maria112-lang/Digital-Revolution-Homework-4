"""Clean the Inside Airbnb Boston listings into a modeling table.

Usage:  python src/prepare.py
Input:  data/raw/listings_2026-09-19.csv.gz  (Inside Airbnb, CC BY 4.0)
Output: data/processed/listings_short_term.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "listings_2026-09-19.csv.gz"
OUT = ROOT / "data" / "processed" / "listings_short_term.csv"

# Amenities that plausibly move price. Matched case-insensitively as substrings.
KEY_AMENITIES = {
    "wifi": "wifi",
    "kitchen": "kitchen",
    "air_conditioning": "air conditioning",
    "free_parking": "free parking",
    "washer": "washer",
    "dryer": "dryer",
    "dishwasher": "dishwasher",
    "workspace": "dedicated workspace",
    "self_checkin": "self check-in",
    "pool": "pool",
    "hot_tub": "hot tub",
    "gym": "gym",
    "patio_balcony": "patio or balcony",
    "pets_allowed": "pets allowed",
    "elevator": "elevator",
}

# Deliberately NOT used as features: columns that are consequences of the
# price (availability, booking/review counts, occupancy, revenue, and the
# "value" review score). An overpriced listing books less, so a model that
# sees low demand would learn to expect a high price and stop flagging it.


def parse_money(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def parse_bathrooms(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    t = text.fillna("").str.lower()
    n = pd.to_numeric(t.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    n = n.where(~t.str.contains("half-bath"), 0.5)
    shared = t.str.contains("shared").astype(int)
    return n, shared


def build(raw_path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    n_raw = len(df)

    df["price"] = parse_money(df["price"])
    df = df[df["price"].notna() & (df["price"] > 0)]
    n_priced = len(df)

    # Scope: short stays only (minimum nights < 28). See README for why.
    df = df[df["minimum_nights"] < 28].copy()

    out = pd.DataFrame({
        "id": df["id"],
        "host_id": df["host_id"],
        "name": df["name"],
        "price": df["price"],
        "log_price": np.log(df["price"]),
        "neighbourhood": df["neighbourhood_cleansed"],
        "room_type": df["room_type"],
        "property_type": df["property_type"],
        "latitude": df["latitude"],
        "longitude": df["longitude"],
        "accommodates": df["accommodates"],
        "bedrooms": df["bedrooms"],
        "beds": df["beds"],
        "minimum_nights": df["minimum_nights"],
        "instant_bookable": (df["instant_bookable"] == "t").astype(int),
        "host_is_superhost": (df["host_is_superhost"] == "t").astype(int),
        "host_listings_count": df["calculated_host_listings_count"],
        "host_years": df["hosts_time_as_host_years"],
    })
    out["bathrooms"], out["bath_shared"] = parse_bathrooms(df["bathrooms_text"])

    # Quote context: the price is a quote for specific dates.
    checkin = pd.to_datetime(df["price_quote_checkin_date"], errors="coerce")
    checkout = pd.to_datetime(df["price_quote_checkout_date"], errors="coerce")
    out["quote_month"] = checkin.dt.month
    out["quote_nights"] = (checkout - checkin).dt.days

    # Quality signals (not price-driven). Missing = no reviews yet.
    for c in ["rating", "accuracy", "cleanliness", "checkin", "communication", "location"]:
        out[f"review_{c}"] = df[f"review_scores_{c}"]
    out["has_reviews"] = df["review_scores_rating"].notna().astype(int)

    amen = df["amenities"].fillna("").str.lower()
    out["n_amenities"] = amen.str.count('",') + (amen.str.len() > 2).astype(int)
    for col, needle in KEY_AMENITIES.items():
        out[f"am_{col}"] = amen.str.contains(needle, regex=False).astype(int)

    print(f"raw listings: {n_raw} | with price: {n_priced} | short-term kept: {len(out)}")
    return out.reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table = build()
    table.to_csv(OUT, index=False)
    miss = table.isna().mean()
    print("columns with missing values:\n", miss[miss > 0].round(3).to_string())
    print(f"wrote {OUT.relative_to(ROOT)}")
