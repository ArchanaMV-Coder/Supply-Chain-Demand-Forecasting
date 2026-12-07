from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_PATH = RAW_DIR / "train.csv"
OUTPUT_PATH = PROCESSED_DIR / "daily_sales_features.csv"

print("Loading sales data...")
df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

print("Aggregating daily sales by store and product family...")
df = (
    df.groupby(["date", "store_nbr", "family"], as_index=False)
      .agg(
          sales=("sales", "sum"),
          onpromotion=("onpromotion", "sum")
      )
)

print("Creating calendar features...")
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

df = df.sort_values(["store_nbr", "family", "date"])
df.to_csv(OUTPUT_PATH, index=False)

print("\nFeature preparation completed.")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Unique stores: {df['store_nbr'].nunique()}")
print(f"Product families: {df['family'].nunique()}")
print(f"Output size: {OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB")
print(f"Saved to: {OUTPUT_PATH}")
print("\nFirst five rows:")
print(df.head().to_string(index=False))
