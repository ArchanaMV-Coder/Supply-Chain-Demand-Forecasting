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

TRAIN_PATH = DATA_DIR / "train_features.csv"
VALIDATION_PATH = DATA_DIR / "validation_features.csv"

FEATURES = [
    "store_nbr",
    "family",
    "onpromotion",
    "day_of_week",
    "day_of_month",
    "month",
    "year",
    "is_weekend",
]
TARGET = "sales"

print("Loading training and validation datasets...")
train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

# Use a smaller training sample for the first baseline model.
# Sampling is chronological-stratified only by selecting every nth row,
# keeping memory and training time manageable on a typical laptop.
sample_size = min(500_000, len(train_df))
step = max(1, len(train_df) // sample_size)
train_sample = train_df.iloc[::step].copy()

print(f"Training sample rows: {len(train_sample):,}")
print(f"Validation rows: {len(validation_df):,}")

categorical_features = ["family"]
numeric_features = [feature for feature in FEATURES if feature not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "family",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
        ("numeric", "passthrough", numeric_features),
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

print("\nTraining Random Forest baseline...")
model.fit(train_sample[FEATURES], train_sample[TARGET])

print("Predicting validation sales...")
predictions = model.predict(validation_df[FEATURES])
predictions = np.maximum(predictions, 0)

mae = mean_absolute_error(validation_df[TARGET], predictions)
rmse = np.sqrt(mean_squared_error(validation_df[TARGET], predictions))

print("\nValidation results")
print("-" * 40)
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

model_path = MODEL_DIR / "baseline_random_forest.joblib"
joblib.dump(model, model_path)

metrics_path = MODEL_DIR / "baseline_metrics.csv"
pd.DataFrame(
    [
        {
            "model": "Random Forest Baseline",
            "mae": mae,
            "rmse": rmse,
            "training_sample_rows": len(train_sample),
            "validation_rows": len(validation_df),
        }
    ]
).to_csv(metrics_path, index=False)

print(f"\nModel saved to: {model_path}")
print(f"Metrics saved to: {metrics_path}")
print("\nBaseline training completed.")
