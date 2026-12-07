
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"
RAW_DIR = PROJECT_DIR / "data" / "raw"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "random_forest_lag.joblib"
TEST_PATH = RAW_DIR / "test.csv"
HISTORY_PATH = DATA_DIR / "daily_sales_features.csv"

FORECAST_PATH = DATA_DIR / "recursive_forecasts.csv"
SUBMISSION_PATH = DATA_DIR / "recursive_submission.csv"


# --------------------------------------------------
# 2. MODEL FEATURES
# These must match the training feature order.
# --------------------------------------------------

FEATURES = [
    "store_nbr",
    "family",
    "onpromotion",
    "day_of_week",
    "day_of_month",
    "month",
    "year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
]


# --------------------------------------------------
# 3. LOAD TRAINED MODEL AND TEST DATA
# --------------------------------------------------

print("\nLoading trained forecasting model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

print("\nLoading test data...")

test_df = pd.read_csv(
    TEST_PATH,
    parse_dates=["date"]
)

test_df = test_df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

print(f"Test rows: {len(test_df):,}")
print(f"Forecast start: {test_df['date'].min().date()}")
print(f"Forecast end: {test_df['date'].max().date()}")


# --------------------------------------------------
# 4. LOAD HISTORICAL SALES
# --------------------------------------------------

print("\nLoading historical sales...")

history_df = pd.read_csv(
    HISTORY_PATH,
    usecols=["date", "store_nbr", "family", "sales"],
    parse_dates=["date"]
)

first_forecast_date = test_df["date"].min()

# Only use sales recorded before the forecast begins.
history_df = history_df[
    history_df["date"] < first_forecast_date
].copy()

history_df = history_df.sort_values(
    ["store_nbr", "family", "date"]
)

# Keep the latest seven actual sales for every store-family pair.
latest_history = (
    history_df
    .groupby(["store_nbr", "family"], sort=False)
    .tail(7)
)

history = (
    latest_history
    .groupby(["store_nbr", "family"], sort=False)["sales"]
    .apply(list)
    .to_dict()
)

expected_pairs = (
    test_df[["store_nbr", "family"]]
    .drop_duplicates()
    .shape[0]
)

if len(history) != expected_pairs:
    raise ValueError(
        f"History contains {len(history)} pairs, "
        f"but test data requires {expected_pairs}."
    )

if any(len(values) != 7 for values in history.values()):
    raise ValueError(
        "Some store-family pairs do not have exactly seven "
        "historical sales values."
    )

print(f"Store-family pairs prepared: {len(history):,}")
print("Seven historical sales values available for every pair.")


# --------------------------------------------------
# 5. RECURSIVE FORECASTING
# --------------------------------------------------

print("\nStarting recursive forecasting...")

forecast_records = []

forecast_dates = sorted(test_df["date"].unique())

for day_number, forecast_date in enumerate(forecast_dates, start=1):

    print(
        f"Forecasting day {day_number}/{len(forecast_dates)}: "
        f"{pd.Timestamp(forecast_date).date()}"
    )

    day_df = test_df[
        test_df["date"] == forecast_date
    ]

    feature_records = []
    day_pairs = []

    # Build model inputs for this forecast date.
    for row in day_df.itertuples(index=False):

        pair = (int(row.store_nbr), row.family)

        previous_sales = history[pair]

        weekday = pd.Timestamp(row.date).dayofweek

        features = {
            "store_nbr": int(row.store_nbr),
            "family": row.family,
            "onpromotion": float(row.onpromotion),
            "day_of_week": weekday,
            "day_of_month": pd.Timestamp(row.date).day,
            "month": pd.Timestamp(row.date).month,
            "year": pd.Timestamp(row.date).year,
            "is_weekend": int(weekday >= 5),

            # Same definitions used during model training.
            "lag_1": previous_sales[-1],
            "lag_7": previous_sales[-7],
            "rolling_mean_7": float(np.mean(previous_sales)),
        }

        feature_records.append(features)
        day_pairs.append(pair)

    # Maintain the exact feature order used during training.
    X_forecast = pd.DataFrame(
        feature_records,
        columns=FEATURES
    )

    # Predict the entire day's store-family combinations.
    predictions = model.predict(X_forecast)

    # Negative sales are not meaningful.
    predictions = np.maximum(predictions, 0)

    # Save predictions and feed them into the next forecast day.
    for row, pair, prediction in zip(
        day_df.itertuples(index=False),
        day_pairs,
        predictions
    ):

        prediction = float(prediction)

        forecast_records.append({
            "id": int(row.id),
            "date": row.date,
            "store_nbr": int(row.store_nbr),
            "family": row.family,
            "onpromotion": int(row.onpromotion),
            "predicted_sales": prediction,
        })

        # Add today's prediction to the history.
        # It will be used when forecasting the next day.
        history[pair].append(prediction)

        # Retain only the latest seven values.
        history[pair] = history[pair][-7:]


# --------------------------------------------------
# 6. CREATE AND VALIDATE FORECAST OUTPUT
# --------------------------------------------------

print("\nCreating forecast output...")

forecast_df = pd.DataFrame(forecast_records)

forecast_df = forecast_df.sort_values("id").reset_index(drop=True)

if len(forecast_df) != len(test_df):
    raise ValueError(
        "Forecast row count does not match test row count."
    )

if forecast_df["predicted_sales"].isna().any():
    raise ValueError("Missing predictions were detected.")

if not np.isfinite(forecast_df["predicted_sales"]).all():
    raise ValueError("Invalid infinite or non-finite predictions detected.")

if (forecast_df["predicted_sales"] < 0).any():
    raise ValueError("Negative predictions were detected.")

if forecast_df["id"].duplicated().any():
    raise ValueError("Duplicate test IDs were detected.")


# --------------------------------------------------
# 7. SAVE FORECASTS AND KAGGLE SUBMISSION
# --------------------------------------------------

forecast_df.to_csv(
    FORECAST_PATH,
    index=False
)

submission_df = forecast_df[["id", "predicted_sales"]].rename(
    columns={"predicted_sales": "sales"}
)

submission_df.to_csv(
    SUBMISSION_PATH,
    index=False
)


# --------------------------------------------------
# 8. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 55)
print("RECURSIVE FORECASTING COMPLETED")
print("=" * 55)

print(f"Total forecast rows: {len(forecast_df):,}")
print(f"Forecast dates: {forecast_df['date'].nunique()}")
print(f"Store-family pairs: {expected_pairs:,}")

print("\nPredicted sales summary:")

print(
    forecast_df["predicted_sales"].describe().round(2)
)

print("\nOutput files:")
print(f"Full forecasts: {FORECAST_PATH}")
print(f"Kaggle submission: {SUBMISSION_PATH}")

print("\nFirst five predictions:")

print(
    forecast_df.head().to_string(index=False)
)

print("\nAll forecast validation checks passed.")
