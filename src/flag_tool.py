"""Check one Boston Airbnb listing for overpricing.

Usage (command line):
    python src/flag_tool.py examples/listing.json

Usage (Python):
    from flag_tool import flag_listing
    flag_listing({"price": 450, "neighbourhood": "Back Bay", "room_type": "Entire home/apt",
                  "accommodates": 4, "bedrooms": 2, "bathrooms_text": "1 bath"})

Input handling:
  * Required fields missing, wrong types, or impossible values -> InvalidListing
    with a message listing every problem (nothing is silently guessed).
  * Optional fields missing -> filled the same way as in training (median /
    "no reviews yet"), and a warning is returned.
  * Values outside what the model saw in training (e.g. 8 bedrooms, an unknown
    neighbourhood, a location outside Boston) -> still scored, but with a
    warning that the estimate is unreliable, and flagged results are marked
    low-confidence.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import KEY_AMENITIES, parse_bathrooms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROOM_TYPES = {"Entire home/apt", "Private room", "Hotel room", "Shared room"}
BOSTON_BOX = {"lat": (42.22, 42.41), "lon": (-71.20, -70.98)}
REQUIRED = {"price": (int, float), "neighbourhood": str, "room_type": str,
            "accommodates": (int, float), "bedrooms": (int, float), "bathrooms_text": str}


class InvalidListing(ValueError):
    """Raised when a listing cannot be scored at all."""


_cache = {}


def _load():
    if not _cache:
        bundle = pickle.load(open(ROOT / "models" / "models.pkl", "rb"))
        train = pd.read_csv(ROOT / "data" / "processed" / "listings_short_term.csv")
        split = pd.read_csv(ROOT / "data" / "processed" / "split.csv")
        train = train[train.id.isin(split.loc[split.split == "train", "id"])]
        thr = json.load(open(ROOT / "results" / "flag_metrics.json"))["thresholds_log"]["lightgbm"]
        _cache.update(model=bundle["models"]["lightgbm"], features=bundle["features"], train=train, threshold=thr)
    return _cache


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def validate(listing: dict) -> list[str]:
    """Return a list of problems that make the listing impossible to score."""
    if not isinstance(listing, dict):
        return [f"listing must be a dict / JSON object, got {type(listing).__name__}"]
    errors = []
    for field, typ in REQUIRED.items():
        if field not in listing or listing[field] is None:
            errors.append(f"missing required field '{field}'")
        elif typ is str and not isinstance(listing[field], str):
            errors.append(f"'{field}' must be text, got {listing[field]!r}")
        elif typ is not str and not _is_number(listing[field]):
            errors.append(f"'{field}' must be a number, got {listing[field]!r}")
    if errors:
        return errors
    if listing["price"] <= 0:
        errors.append(f"'price' must be positive, got {listing['price']}")
    if listing["price"] > 50_000:
        errors.append(f"'price' of {listing['price']} per night is not plausible")
    if not 1 <= listing["accommodates"] <= 50:
        errors.append(f"'accommodates' must be between 1 and 50, got {listing['accommodates']}")
    if not 0 <= listing["bedrooms"] <= 30:
        errors.append(f"'bedrooms' must be between 0 and 30, got {listing['bedrooms']}")
    if listing["room_type"] not in ROOM_TYPES:
        errors.append(f"'room_type' must be one of {sorted(ROOM_TYPES)}, got {listing['room_type']!r}")
    n_bath, _ = parse_bathrooms(pd.Series([listing["bathrooms_text"]]))
    if pd.isna(n_bath[0]):
        errors.append(f"could not read a number of bathrooms from {listing['bathrooms_text']!r} (try '1 bath')")
    mn = listing.get("minimum_nights")
    if mn is not None and _is_number(mn) and mn >= 28:
        errors.append("the model only covers short stays (minimum nights < 28)")
    return errors


def to_features(listing: dict, warnings: list) -> pd.DataFrame:
    c = _load()
    train = c["train"]
    row = {f: np.nan for f in c["features"]}
    row.update({k: listing[k] for k in ["neighbourhood", "room_type", "accommodates", "bedrooms"]})
    row["bathrooms"], row["bath_shared"] = (s[0] for s in parse_bathrooms(pd.Series([listing["bathrooms_text"]])))

    optional_numeric = ["latitude", "longitude", "beds", "minimum_nights", "host_listings_count", "host_years",
                        "quote_month", "quote_nights"]
    for k in optional_numeric:
        v = listing.get(k)
        if v is None:
            continue
        if _is_number(v):
            row[k] = v
        else:
            warnings.append(f"ignored '{k}': expected a number, got {v!r}")
    for k in ["instant_bookable", "host_is_superhost"]:
        if k in listing:
            row[k] = int(bool(listing[k]))

    row["property_type"] = listing.get("property_type") or (
        "Entire rental unit" if listing["room_type"] == "Entire home/apt" else "Private room in rental unit")
    if "property_type" not in listing:
        warnings.append(f"no 'property_type' given; assumed {row['property_type']!r}")

    reviews = listing.get("review_scores") or {}
    for k in ["rating", "accuracy", "cleanliness", "checkin", "communication", "location"]:
        v = reviews.get(k)
        if v is not None and _is_number(v) and 0 <= v <= 5:
            row[f"review_{k}"] = v
        elif v is not None:
            warnings.append(f"ignored review score '{k}'={v!r}: must be a number from 0 to 5")
    row["has_reviews"] = int(not pd.isna(row["review_rating"]))

    amenities = listing.get("amenities")
    if isinstance(amenities, list):
        text = [str(a).lower() for a in amenities]
        row["n_amenities"] = len(text)
        for col, needle in KEY_AMENITIES.items():
            row[f"am_{col}"] = int(any(needle in a for a in text))
    else:
        warnings.append("no 'amenities' list given; amenity effects use typical values")

    # Missing values must mean the same thing as in training. Features that were
    # sometimes missing in training (beds, review scores = "no reviews yet") stay
    # missing: LightGBM learned how to route them. Features that were never missing
    # in training get the training median (LightGBM would otherwise read them as 0).
    for f in c["features"]:
        if f not in ("neighbourhood", "room_type", "property_type") and pd.isna(row[f]) and train[f].notna().all():
            row[f] = float(train[f].median())
    if pd.isna(row["review_rating"]) and not reviews:
        warnings.append("no review scores given; treated as a listing with no reviews yet")

    # Out-of-range checks: the model is unreliable outside what it has seen.
    if listing["neighbourhood"] not in set(train.neighbourhood):
        warnings.append(f"unknown neighbourhood {listing['neighbourhood']!r}; location is judged by coordinates only")
    if row["property_type"] not in set(train.property_type):
        warnings.append(f"property type {row['property_type']!r} was not seen in training")
    for k in ["bedrooms", "accommodates", "bathrooms"]:
        hi = train[k].quantile(0.99)
        if row[k] > hi:
            warnings.append(f"{k}={row[k]:g} is above 99% of training listings ({hi:g}); "
                            "large homes are under-predicted, so the flag is unreliable")
    if "latitude" in listing and "longitude" in listing and not (
            BOSTON_BOX["lat"][0] <= row["latitude"] <= BOSTON_BOX["lat"][1]
            and BOSTON_BOX["lon"][0] <= row["longitude"] <= BOSTON_BOX["lon"][1]):
        warnings.append("coordinates are outside Boston; the model only covers Boston listings")
    if listing["room_type"] in ("Hotel room", "Shared room"):
        warnings.append(f"few '{listing['room_type']}' listings in training; expect large errors")
    elif "hotel" in str(row["property_type"]).lower():
        # Hotel rooms are often listed as "Private room" with property type
        # "Room in hotel". The model under-prices them (it flags ~21% of hotel
        # rooms in the test set vs ~12% overall), so treat them as unreliable.
        warnings.append(f"property type {row['property_type']!r} is a hotel; the model under-prices hotels, "
                        "expect large errors")
    return pd.DataFrame([row])[c["features"]]


def flag_listing(listing: dict) -> dict:
    """Score a listing. Raises InvalidListing if it cannot be scored."""
    errors = validate(listing)
    if errors:
        raise InvalidListing("; ".join(errors))
    warnings = []
    X = to_features(listing, warnings)
    c = _load()
    fair = float(np.exp(c["model"].predict(X)[0]))
    score = float(np.log(listing["price"]) - np.log(fair))
    flagged = score > c["threshold"]
    unreliable = any("unreliable" in w or "outside Boston" in w or "large errors" in w for w in warnings)
    return {
        "price": float(listing["price"]),
        "fair_price": round(fair, 2),
        "pct_above_fair": round((np.exp(score) - 1) * 100, 1),
        "flag_threshold_pct": round((np.exp(c["threshold"]) - 1) * 100, 1),
        "flagged": bool(flagged),
        "confidence": "low" if unreliable else "normal",
        "warnings": warnings,
    }


def main(argv):
    if len(argv) != 2:
        print("usage: python src/flag_tool.py <listing.json>", file=sys.stderr)
        return 2
    try:
        listing = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"error: file not found: {argv[1]}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as e:
        print(f"error: {argv[1]} is not valid JSON ({e})", file=sys.stderr)
        return 2
    try:
        print(json.dumps(flag_listing(listing), indent=2))
    except InvalidListing as e:
        print(f"invalid listing: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
