"""Export the LightGBM model and a listing lookup table for the in-browser tool.

Usage:  python src/export_web.py      (after train.py and flag_eval.py)
Output: docs/data/model.js       window.MODEL  = trees + everything the feature builder needs
        docs/data/lookup.js      window.LOOKUP = details of every listing in the Sept 2026 snapshot,
                                 so pasting an Airbnb link can fill the form
        tests/web_expected.json  Python flag_tool results for every scorable listing; the
                                 browser version is checked against them (tests/check_web.js)

Listing IDs are stored as strings: many exceed JavaScript's safe-integer range.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flag_tool  # noqa: E402
from prepare import KEY_AMENITIES, RAW, parse_money  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ["rating", "accuracy", "cleanliness", "checkin", "communication", "location"]


def compact_tree(node, nodes):
    """Flatten a LightGBM tree: internal node -> [feat, thr, defaultLeft, missingType, left, right]; leaf -> number."""
    idx = len(nodes)
    nodes.append(None)
    if "leaf_value" in node:
        nodes[idx] = round(node["leaf_value"], 10)
        return idx
    if node["decision_type"] == "==":
        thr = [int(c) for c in str(node["threshold"]).split("||")]
    else:
        thr = node["threshold"]
    left = compact_tree(node["left_child"], nodes)
    right = compact_tree(node["right_child"], nodes)
    nodes[idx] = [node["split_feature"], thr, int(node["default_left"]), node["missing_type"], left, right]
    return idx


def clean(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    return v


def main():
    c = flag_tool._load()
    lgbm = c["model"]
    booster = lgbm.model.booster_
    dump = booster.dump_model()
    assert dump["feature_names"] == c["features"], "feature order mismatch"
    trees = []
    for t in dump["tree_info"]:
        nodes = []
        compact_tree(t["tree_structure"], nodes)
        trees.append(nodes)

    train = c["train"]
    numeric = [f for f in c["features"] if f not in ("neighbourhood", "room_type", "property_type")]
    model = {
        "features": c["features"],
        "categories": lgbm.categories_,
        "trees": trees,
        "medians": {f: float(train[f].median()) for f in numeric if train[f].notna().all()},  # only never-missing features
        "threshold_log": c["threshold"],
        "amenities": KEY_AMENITIES,
        "p99": {k: float(train[k].quantile(0.99)) for k in ["bedrooms", "accommodates", "bathrooms"]},
        "train_neighbourhoods": sorted(train.neighbourhood.unique()),
        "train_property_types": sorted(train.property_type.unique()),
        "boston_box": flag_tool.BOSTON_BOX,
        "room_types": sorted(flag_tool.ROOM_TYPES),
    }

    # ---- lookup table from the raw snapshot (all listings, also unpriced / long-stay)
    raw = pd.read_csv(RAW)
    raw["price"] = parse_money(raw["price"])
    checkin = pd.to_datetime(raw["price_quote_checkin_date"], errors="coerce")
    checkout = pd.to_datetime(raw["price_quote_checkout_date"], errors="coerce")
    names = list(KEY_AMENITIES)
    rows, inputs = {}, {}
    for i, r in raw.iterrows():
        amen = json.loads(r["amenities"]) if isinstance(r["amenities"], str) else []
        low = [str(a).lower() for a in amen]
        mask = sum(1 << j for j, col in enumerate(names) if any(KEY_AMENITIES[col] in a for a in low))
        rec = {
            "name": r["name"], "price": r["price"], "neighbourhood": r["neighbourhood_cleansed"],
            "room_type": r["room_type"], "property_type": r["property_type"],
            "accommodates": r["accommodates"], "bedrooms": r["bedrooms"], "beds": r["beds"],
            "bathrooms_text": r["bathrooms_text"] if isinstance(r["bathrooms_text"], str) else None,
            "latitude": r["latitude"], "longitude": r["longitude"], "minimum_nights": r["minimum_nights"],
            "host_is_superhost": None if pd.isna(r["host_is_superhost"]) else r["host_is_superhost"] == "t",
            "instant_bookable": None if pd.isna(r["instant_bookable"]) else r["instant_bookable"] == "t",
            "host_listings_count": r["calculated_host_listings_count"], "host_years": r["hosts_time_as_host_years"],
            "quote_month": checkin[i].month if pd.notna(checkin[i]) else None,
            "quote_nights": (checkout[i] - checkin[i]).days if pd.notna(checkin[i]) and pd.notna(checkout[i]) else None,
            "quote_checkin": checkin[i].strftime("%Y-%m-%d") if pd.notna(checkin[i]) else None,
            "reviews": [clean(r[f"review_scores_{k}"]) for k in REVIEWS],
            "n_amenities": len(amen), "amenity_mask": mask,
        }
        rec = {k: clean(v) for k, v in rec.items()}
        for k in ("latitude", "longitude"):
            rec[k] = None if rec[k] is None else round(rec[k], 5)
        schema = list(rec)
        rows[str(r["id"])] = list(rec.values())

        # The equivalent Python tool input, for the cross-check.
        listing = {k: rec[k] for k in ["price", "neighbourhood", "room_type", "property_type", "accommodates",
                                       "bedrooms", "bathrooms_text", "latitude", "longitude", "beds",
                                       "minimum_nights", "host_listings_count", "host_years", "quote_month",
                                       "quote_nights", "instant_bookable", "host_is_superhost"]
                   if rec[k] is not None}
        listing["amenities"] = amen
        listing["review_scores"] = {k: v for k, v in zip(REVIEWS, rec["reviews"]) if v is not None}
        try:
            res = flag_tool.flag_listing(listing)
            inputs[str(r["id"])] = {"fair_price": res["fair_price"], "flagged": res["flagged"],
                                    "confidence": res["confidence"], "n_warnings": len(res["warnings"])}
        except flag_tool.InvalidListing as e:
            inputs[str(r["id"])] = {"error": str(e)}

    out = ROOT / "docs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.js").write_text("window.MODEL = " + json.dumps(model, separators=(",", ":")) + ";\n", encoding="utf-8")
    lookup = {"snapshot": "2026-09-19", "amenity_names": names, "review_names": REVIEWS, "schema": schema,
              "listings": rows}
    (out / "lookup.js").write_text("window.LOOKUP = " + json.dumps(lookup, ensure_ascii=False, separators=(",", ":"))
                                   + ";\n", encoding="utf-8")
    (ROOT / "tests" / "web_expected.json").write_text(json.dumps(inputs), encoding="utf-8")
    n_ok = sum("fair_price" in v for v in inputs.values())
    print(f"model: {len(trees)} trees | lookup: {len(rows)} listings | scorable by Python tool: {n_ok}")
    for f in ["model.js", "lookup.js"]:
        print(f"  docs/data/{f}: {(out / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
