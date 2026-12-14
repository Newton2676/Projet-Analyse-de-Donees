# Airbnb Price Prediction

Predicting the nightly price of Airbnb listings from their characteristics — a
feature-engineering-first regression project: the main challenge is turning raw,
text-heavy listing data into features a model can actually learn from.

## Objective

Given ~25 listing attributes (property type, room type, amenities, location,
review scores, host information...), predict **`log_price`** — the logarithm of the
nightly price. Working in log-space keeps the right-skewed price distribution
well-behaved. The deliverable is a submission file mapping each test listing id
to its predicted log-price.

## Pipeline

**1. Text → features.** The `amenities` column is free text
(`{TV,Wifi,"Air conditioning"}`); the top 20 amenities are extracted into binary
indicator columns.

**2. Feature engineering.** Domain-driven combinations on top of the raw columns:
ratios (`bedrooms_per_accommodates`, `beds_per_bedroom`, `accommodates_per_bathroom`),
log transforms of skewed counts, binary indicators (`has_reviews`,
`is_shared_room`, `cleaning_fee_indicator`), and rare categories grouped into "Other".

**3. Preprocessing** (scikit-learn `ColumnTransformer`).
Numeric: median imputation → standard scaling → degree-2 interaction-only
polynomial features. Categorical: constant imputation → one-hot encoding
(unknown categories ignored at inference time).

**4. Model comparison.** Four model families, each wrapped in a `Pipeline`
with `RandomizedSearchCV` (15 candidates, 3-fold CV, R² scoring):
linear regression, random forest, gradient boosting, XGBoost.

**5. Evaluation.** 80/20 train/validation split, R² and RMSE.

**6. Prediction.** The best model is applied to the test set and the results
are written to `MaPredictionFinale.csv`.

## Repository structure

| File | Role |
|------|------|
| `PROJET.ipynb` | Exploration & first pipeline (EDA, first models) |
| `PROJET_FINAL.ipynb` | Final end-to-end pipeline |
| `test.ipynb`, `inspi.ipynb`, `experiments/test_chat.ipynb` | Scratch experiments & inspiration |
| `experiments/test_model_lienaire.py` | Linear model |
| `experiments/test_model_forest.py` | Random forest |
| `experiments/test_model_gradient.py` | Gradient boosting |
| `experiments/test_xgboost.py` | XGBoost |
| `MaPredictionFinale.csv` | Final predictions (deliverable) |
| `prediction_example.csv` | Submission template |
| `experiments/Explication.txt` | Original project statement (French) |

## How to run

The datasets are not committed: place `airbnb_train.csv` and
`airbnb_test.csv` in the repository root.

```bash
pip install -r requirements.txt
python experiments/test_xgboost.py        # or any other experiments/test_model_*.py
# or open PROJET_FINAL.ipynb in Jupyter and run it end to end
```
