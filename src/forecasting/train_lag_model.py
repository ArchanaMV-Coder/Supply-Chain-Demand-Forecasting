from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "sales_lag_features.csv"

TRAIN_END = pd.Timestamp("2017-07-31")
VALIDATION_START = pd.Timestamp("2017-08-01")
VALIDATION_END = pd.Timestamp("2017-08-15")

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
TARGET = "sales"

print("Loading historical features...")
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

train_df = df[df["date"] <= TRAIN_END].copy()
validation_df = df[
    df["date"].between(VALIDATION_START, VALIDATION_END)
].copy()

# Sample training rows to limit memory usage.
sample_size = min(500_000, len(train_df))
step = max(1, len(train_df) // sample_size)
train_sample = train_df.iloc[::step].copy()

print(f"Training sample rows: {len(train_sample):,}")
print(f"Validation rows: {len(validation_df):,}")

preprocessor = ColumnTransformer(
    transformers=[
        ("family", OneHotEncoder(handle_unknown="ignore"), ["family"]),
        (
            "numeric",
            "passthrough",
            [f for f in FEATURES if f != "family"],
        ),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=60,
                max_depth=16,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

print("\nTraining Random Forest with historical features...")
model.fit(train_sample[FEATURES], train_sample[TARGET])

print("Evaluating validation predictions...")
predictions = np.maximum(model.predict(validation_df[FEATURES]), 0)
actual = validation_df[TARGET].to_numpy()

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))

print("\nValidation metrics")
print("-" * 40)
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

model_path = MODEL_DIR / "random_forest_lag.joblib"
joblib.dump(model, model_path)

metrics_path = MODEL_DIR / "lag_model_metrics.csv"
pd.DataFrame([{
    "model": "Random Forest with Historical Features",
    "mae": mae,
    "rmse": rmse,
    "training_sample_rows": len(train_sample),
    "validation_rows": len(validation_df),
    "forecast_setup": "Rolling one-day-ahead; actual prior-day sales assumed available",
}]).to_csv(metrics_path, index=False)

print(f"\nModel saved to: {model_path}")
print(f"Metrics saved to: {metrics_path}")
print("\nTraining completed.")
