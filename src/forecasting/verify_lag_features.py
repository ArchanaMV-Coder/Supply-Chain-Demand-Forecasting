from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "sales_lag_features.csv"

print("Loading historical feature data...")
df = pd.read_csv(
    DATA_PATH,
    usecols=["date", "store_nbr", "family", "sales", "lag_1", "lag_7", "rolling_mean_7"],
    parse_dates=["date"]
)

print("\nDate coverage")
print("-" * 40)
print(f"First date: {df['date'].min().date()}")
print(f"Last date:  {df['date'].max().date()}")

print("\nRecords by period")
print("-" * 40)
periods = [
    ("Training", "2013-01-01", "2017-07-31"),
    ("Validation", "2017-08-01", "2017-08-15"),
]

for name, start, end in periods:
    subset = df[df["date"].between(start, end)]
    print(f"{name}: {len(subset):,} rows")

print("\nHistorical feature checks")
print("-" * 40)
print(f"Missing lag_1: {df['lag_1'].isna().sum():,}")
print(f"Missing lag_7: {df['lag_7'].isna().sum():,}")
print(f"Missing rolling_mean_7: {df['rolling_mean_7'].isna().sum():,}")

print("\nVerification completed.")
