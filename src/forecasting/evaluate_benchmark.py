from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"

train = pd.read_csv(DATA_DIR / "train_features.csv")
validation = pd.read_csv(DATA_DIR / "validation_features.csv")

keys = ["store_nbr", "family"]

print("Calculating average training sales by store and family...")
averages = (
    train.groupby(keys, as_index=False)["sales"]
    .mean()
    .rename(columns={"sales": "predicted_sales"})
)

print("Creating benchmark predictions...")
evaluation = validation[keys + ["sales"]].merge(
    averages,
    on=keys,
    how="left",
    validate="many_to_one"
)

evaluation["predicted_sales"] = evaluation["predicted_sales"].fillna(0)
predictions = np.maximum(evaluation["predicted_sales"].to_numpy(), 0)
actual = evaluation["sales"].to_numpy()

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))

print("\nAverage-sales benchmark results")
print("-" * 40)
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

baseline_path = MODEL_DIR / "baseline_metrics.csv"
if baseline_path.exists():
    previous = pd.read_csv(baseline_path)
    print("\nComparison with Random Forest")
    print("-" * 40)
    print(f"Random Forest MAE:  {previous.loc[0, 'mae']:.4f}")
    print(f"Benchmark MAE:      {mae:.4f}")
    print(f"Random Forest RMSE: {previous.loc[0, 'rmse']:.4f}")
    print(f"Benchmark RMSE:     {rmse:.4f}")

print("\nBenchmark evaluation completed.")
