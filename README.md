# Is this Airbnb overpriced? An ML price check for Boston listings

MIT 15.561 – HW 4 (AI-assisted machine learning project).

This project trains a model that estimates the **fair nightly price** of a Boston Airbnb short-stay listing from its
features: location, size, room and property type, bathrooms, amenities and reviews. It **flags** a listing when the
actual price is more than about 54% above that estimate. The model (LightGBM) is compared with linear regression
and with a non-AI "comps" rule (the median price of listings in the same neighbourhood with the same room type and bedroom count).

**Webpage:** https://maria112-lang.github.io/Digital-Revolution-Homework-4/ (source: [docs/index.html](docs/index.html))

## Main results (held-out test set: 472 listings from 162 hosts not used in training)

| Method | Mean error | Median error | MAPE | R² (log price) |
|---|---|---|---|---|
| Comps rule (non-AI) | $167 | $86 | 35.3% | 0.33 |
| Ridge regression | $131 | $70 | 27.5% | 0.63 |
| **LightGBM** | **$128** | **$61** | **24.6%** | **0.65** |

Flagging was tested by inflating the prices of a random 20% of test listings (50 repeats). With LightGBM:

| Inflation | Share of inflated listings caught | PR-AUC (random guessing = 0.20) |
|---|---|---|
| +20% | 25% | 0.31 |
| +50% | 52% | 0.49 |
| +100% | 87% | 0.72 |

The comps rule scores 21%, 35% and 63% on the same measure.

## Repository layout

```
data/raw/                  Inside Airbnb Boston snapshots (downloaded, unmodified)
data/processed/            cleaned table, train/test split, model predictions
src/prepare.py             cleaning + features
src/models.py              comps baseline, Ridge, LightGBM definitions
src/train.py               host-grouped split, CV tuning, training, price metrics
src/flag_eval.py           flag thresholds + injected-overpricing evaluation
src/analyze.py             failure analysis, feature importance, webpage data
src/snapshot_check.py      June vs Sept price changes (why they are not used as labels)
src/flag_tool.py           check one listing (with input validation)
src/export_web.py          export the model + listing lookup for the in-browser tool
tests/test_flag_tool.py    tests for input handling
tests/test_consistency.py  tool gives the same prices as the evaluated model
tests/check_web.js         browser tool gives the same results as the Python tool
examples/listing.json      example input for the tool
results/                   metrics and tables (CSV / JSON)
docs/                      the webpage (index.html, tool.js, data/results.js, model.js, lookup.js)
```

## Reproduce the numbers and figures

Requires Python 3.11 or later (developed with 3.13).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python src/prepare.py         # -> data/processed/listings_short_term.csv (2,329 listings)
python src/train.py           # -> split, predictions, results/price_metrics.json  (~1 min)
python src/flag_eval.py       # -> results/flag_metrics.json, results/flagged_test_listings.csv
python src/analyze.py         # -> results/error_breakdown.csv, docs/data/results.js
python src/snapshot_check.py  # -> results/snapshot_check.json
python src/export_web.py      # -> docs/data/model.js, lookup.js (the in-browser tool)
python -m pytest tests        # 21 tests
node tests/check_web.js       # browser tool == Python tool on all 4,368 listings
```

All randomness is seeded (`SEED = 42` for the split and models, `default_rng(0)` for the injections), so the
outputs match the numbers above. The webpage reads every chart and table from `docs/data/results.js`, so after
re-running the scripts, open `docs/index.html` in a browser to see the regenerated page.

## Data

- **Source:** [Inside Airbnb – Boston](https://insideairbnb.com/get-the-data/), listings scraped 2026-09-19
  (`data/raw/listings_2026-09-19.csv.gz`) and 2026-06-15 (`data/raw/listings_2026-06-15.csv.gz`). License: CC BY 4.0.
- Direct download links:
  - https://data.insideairbnb.com/united-states/ma/boston/2026-09-19/data/listings.csv.gz
  - https://data.insideairbnb.com/united-states/ma/boston/2026-06-15/data/listings.csv.gz
- **Filters:** listings with a price (3,486 of 4,368), then short stays only (minimum nights < 28): 2,329 listings.
- **Excluded features:** availability, review counts, occupancy, revenue and the "value" rating. These are
  consequences of the price, and including them would hide overpricing from the model.

## Evaluation design

- 20% of **hosts** are held out as the test set (`GroupShuffleSplit`), so a host's listings are never split between train and test.
- LightGBM settings are tuned with 5-fold `GroupKFold` cross-validation on the training set only. The test set is scored once.
- The flag threshold is the 90th percentile of out-of-fold "price above fair" scores on the training set.
- There is no real "overpriced" label, so a random 20% of test listings get their price inflated by ×1.2, ×1.5, ×2 or ×3. We then
  measure PR-AUC, ROC-AUC, precision, recall and the false-flag rate (mean of 50 repeats).

## Try it in the browser

The webpage has a **Try the tool** section. Paste a link to a Boston Airbnb listing (or click an example) and the form fills
in automatically, if the listing is in the September 2026 Inside Airbnb data. Otherwise, fill in the details by hand.
Airbnb doesn't let other websites read its pages, so links are matched against the data, not fetched. The model runs entirely in
the browser (`docs/tool.js` evaluates the exported LightGBM trees), and `tests/check_web.js` checks that it gives the same
result as the Python tool for all 4,368 listings. A specific listing can be shared as `index.html#try=<listing id>`.

## Check a single listing (command line)

Run `train.py` and `flag_eval.py` first: they create the trained model (`models/`, not committed) and the flag threshold.

```bash
python src/flag_tool.py examples/listing.json
python src/flag_tool.py examples/hotel_ivy.json   # real hotel listing: flagged, but low confidence
```

Required fields: `price`, `neighbourhood`, `room_type`, `accommodates`, `bedrooms` and `bathrooms_text`.
Optional fields: `property_type`, `latitude`, `longitude`, `beds`, `amenities` (a list), `review_scores` (an object),
`minimum_nights`, `instant_bookable`, `host_is_superhost`, `host_listings_count`, `host_years`, `quote_month` and `quote_nights`.

The tool handles bad input in three ways:
- **Rejected:** invalid input, such as missing fields, wrong types, impossible values or stays of 28+ nights, is rejected with every problem listed.
- **Low confidence:** inputs outside the training data, such as very large homes, locations outside Boston or hotel rooms (also when listed as a "Private room" in a hotel), are scored but marked
  `"confidence": "low"`, with warnings.
- **Defaults:** missing optional fields are filled with training-set defaults, and a warning is shown.

## Notes

- The project uses no API keys or secrets.
- Built with Claude Code as the AI coding agent. The reflection report is submitted separately.
