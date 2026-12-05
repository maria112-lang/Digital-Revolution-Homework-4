"""Tests for input handling in src/flag_tool.py.   Run:  python -m pytest tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flag_tool import InvalidListing, flag_listing  # noqa: E402

GOOD = {"price": 250, "neighbourhood": "South End", "room_type": "Entire home/apt",
        "accommodates": 4, "bedrooms": 2, "bathrooms_text": "1 bath",
        "property_type": "Entire rental unit", "latitude": 42.34, "longitude": -71.07,
        "amenities": ["Wifi", "Kitchen", "Washer", "Dryer", "Air conditioning"],
        "review_scores": {"rating": 4.8, "location": 4.9}}


def test_valid_listing_returns_estimate():
    r = flag_listing(GOOD)
    assert r["fair_price"] > 0 and r["confidence"] == "normal"
    assert isinstance(r["flagged"], bool)


def test_tripling_price_gets_flagged():
    fair = flag_listing(GOOD)["fair_price"]
    assert flag_listing({**GOOD, "price": fair * 3})["flagged"]
    assert not flag_listing({**GOOD, "price": fair})["flagged"]


@pytest.mark.parametrize("change, message", [
    ({"price": None}, "missing required field 'price'"),
    ({"price": -10}, "must be positive"),
    ({"price": "cheap"}, "must be a number"),
    ({"price": float("nan")}, "must be a number"),
    ({"bedrooms": True}, "must be a number"),
    ({"accommodates": 0}, "between 1 and 50"),
    ({"room_type": "Castle"}, "must be one of"),
    ({"bathrooms_text": "lots"}, "could not read a number of bathrooms"),
    ({"minimum_nights": 30}, "short stays"),
])
def test_invalid_inputs_are_rejected(change, message):
    with pytest.raises(InvalidListing, match=message):
        flag_listing({**GOOD, **change})


def test_all_problems_reported_at_once():
    with pytest.raises(InvalidListing) as e:
        flag_listing({"price": 100})
    assert str(e.value).count("missing required field") == 5


def test_not_a_dict():
    with pytest.raises(InvalidListing):
        flag_listing(["price", 100])


def test_minimal_listing_works_with_warnings():
    minimal = {k: GOOD[k] for k in ["price", "neighbourhood", "room_type", "accommodates", "bedrooms", "bathrooms_text"]}
    r = flag_listing(minimal)
    assert r["fair_price"] > 0
    assert any("amenities" in w for w in r["warnings"])


@pytest.mark.parametrize("change, warning", [
    ({"bedrooms": 9, "accommodates": 16}, "unreliable"),
    ({"neighbourhood": "Cambridge"}, "unknown neighbourhood"),
    ({"latitude": 40.7, "longitude": -74.0}, "outside Boston"),
    ({"room_type": "Hotel room"}, "large errors"),
])
def test_out_of_range_inputs_warn_and_lower_confidence(change, warning):
    r = flag_listing({**GOOD, **change})
    assert any(warning in w for w in r["warnings"])
    if warning != "unknown neighbourhood":
        assert r["confidence"] == "low"


def test_hotel_listed_as_private_room_gets_low_confidence():
    # Real case: Hotel Ivy Boston Common is listed as a "Private room" with
    # property type "Room in hotel"; it was flagged with normal confidence.
    r = flag_listing({**GOOD, "room_type": "Private room", "property_type": "Room in hotel"})
    assert r["confidence"] == "low"
    assert any("hotel" in w for w in r["warnings"])


def test_bad_optional_values_are_ignored_with_warning():
    r = flag_listing({**GOOD, "beds": "two", "review_scores": {"rating": 11}})
    assert any("'beds'" in w for w in r["warnings"])
    assert any("rating" in w for w in r["warnings"])
