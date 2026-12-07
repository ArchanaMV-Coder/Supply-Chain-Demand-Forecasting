from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"

INPUT_PATH = DATA_DIR / "daily_sales_features.csv"
OUTPUT_PATH = DATA_DIR / "sales_lag_features.csv"

print("Loading sales data...")
df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

group_columns = ["store_nbr", "family"]
grouped_sales = df.groupby(group_columns, sort=False)["sales"]

print("Creating previous-day sales feature...")
df["lag_1"] = grouped_sales.shift(1)

print("Creating previous-week sales feature...")
df["lag_7"] = grouped_sales.shift(7)

print("Creating previous 7-day average...")
df["rolling_mean_7"] = (
    df.groupby(group_columns, sort=False)["sales"]
      .transform(lambda series: series.shift(1).rolling(7, min_periods=7).mean())
)

print("Removing rows without sufficient historical sales...")
before = len(df)
df = df.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"]).copy()
removed = before - len(df)

df.to_csv(OUTPUT_PATH, index=False)

print("\nHistorical feature preparation completed.")
print("-" * 45)
print(f"Rows before: {before:,}")
print(f"Rows removed: {removed:,}")
print(f"Rows saved: {len(df):,}")
print(f"Missing lag values: {df[['lag_1', 'lag_7', 'rolling_mean_7']].isna().sum().sum():,}")
print(f"Saved to: {OUTPUT_PATH}")
print("\nFirst five rows:")
print(
    df[
        ["date", "store_nbr", "family", "sales",
         "lag_1", "lag_7", "rolling_mean_7"]
    ].head().to_string(index=False)
)
