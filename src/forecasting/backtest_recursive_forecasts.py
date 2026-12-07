
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PATHS AND MODEL FEATURES
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "random_forest_lag.joblib"

HISTORY_PATH = DATA_DIR / "daily_sales_features.csv"
VALIDATION_PATH = DATA_DIR / "validation_features.csv"

OUTPUT_PATH = DATA_DIR / "recursive_validation_predictions.csv"
METRICS_PATH = DATA_DIR / "recursive_validation_metrics.csv"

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
# 2. LOAD MODEL
# --------------------------------------------------

print("\nLoading trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# --------------------------------------------------
# 3. LOAD VALIDATION DATA
# --------------------------------------------------

print("\nLoading validation data...")

validation_df = pd.read_csv(
    VALIDATION_PATH,
    parse_dates=["date"]
)

validation_df = validation_df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

first_date = validation_df["date"].min()

print(f"Validation rows: {len(validation_df):,}")
print(f"Start date: {first_date.date()}")
print(f"End date: {validation_df['date'].max().date()}")


# --------------------------------------------------
# 4. PREPARE HISTORICAL SALES
# --------------------------------------------------

print("\nPreparing historical sales...")

history_df = pd.read_csv(
    HISTORY_PATH,
    usecols=["date", "store_nbr", "family", "sales"],
    parse_dates=["date"]
)

# Only sales before the validation period are allowed.
history_df = history_df[
    history_df["date"] < first_date
].copy()

history_df = history_df.sort_values(
    ["store_nbr", "family", "date"]
)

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
    validation_df[["store_nbr", "family"]]
    .drop_duplicates()
    .shape[0]
)

if len(history) != expected_pairs:
    raise ValueError("Historical store-family pairs do not match validation data.")

if any(len(values) != 7 for values in history.values()):
    raise ValueError("Some pairs do not have seven historical sales values.")

print(f"Historical pairs prepared: {len(history):,}")


# --------------------------------------------------
# 5. RECURSIVE VALIDATION
# --------------------------------------------------

print("\nStarting recursive backtesting...")

prediction_records = []

validation_dates = sorted(validation_df["date"].unique())

for day_number, forecast_date in enumerate(validation_dates, start=1):

    print(
        f"Backtesting day {day_number}/{len(validation_dates)}: "
        f"{pd.Timestamp(forecast_date).date()}"
    )

    day_df = validation_df[
        validation_df["date"] == forecast_date
    ]

    feature_records = []
    day_pairs = []

    for row in day_df.itertuples(index=False):

        pair = (int(row.store_nbr), row.family)

        previous_sales = history[pair]

        date = pd.Timestamp(row.date)
        weekday = date.dayofweek

        features = {
            "store_nbr": int(row.store_nbr),
            "family": row.family,
            "onpromotion": float(row.onpromotion),
            "day_of_week": weekday,
            "day_of_month": date.day,
            "month": date.month,
            "year": date.year,
            "is_weekend": int(weekday >= 5),
            "lag_1": previous_sales[-1],
            "lag_7": previous_sales[-7],
            "rolling_mean_7": float(np.mean(previous_sales)),
        }

        feature_records.append(features)
        day_pairs.append(pair)

    X = pd.DataFrame(feature_records, columns=FEATURES)

    predictions = np.maximum(model.predict(X), 0)

    for row, pair, prediction in zip(
        day_df.itertuples(index=False),
        day_pairs,
        predictions
    ):

        prediction = float(prediction)

        prediction_records.append({
            "date": row.date,
            "store_nbr": int(row.store_nbr),
            "family": row.family,
            "actual_sales": float(row.sales),
            "predicted_sales": prediction,
        })

        # Only the prediction enters future history.
        history[pair].append(prediction)
        history[pair] = history[pair][-7:]


# --------------------------------------------------
# 6. CALCULATE BACKTEST METRICS
# --------------------------------------------------

print("\nCalculating recursive validation metrics...")

results = pd.DataFrame(prediction_records)

actual = results["actual_sales"]
predicted = results["predicted_sales"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

metrics = pd.DataFrame([{
    "validation_days": len(validation_dates),
    "forecast_rows": len(results),
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
}])

results.to_csv(OUTPUT_PATH, index=False)
metrics.to_csv(METRICS_PATH, index=False)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 50)
print("RECURSIVE BACKTEST COMPLETED")
print("=" * 50)

print(f"Validation days: {len(validation_dates)}")
print(f"Predictions evaluated: {len(results):,}")

print(f"\nMAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")

print("\nSaved files:")
print(OUTPUT_PATH)
print(METRICS_PATH)

print("\nFirst five results:")
print(results.head().to_string(index=False))

print("\nBacktesting completed successfully.")
