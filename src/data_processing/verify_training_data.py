from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "train_clean.csv"

print("Loading prepared training data...")
df = pd.read_csv(DATA_PATH, nrows=1000)

print("\nDataset verification")
print("-" * 45)
print(f"Rows inspected: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Column names: {list(df.columns)}")

print("\nFirst five records:")
print(df.head().to_string(index=False))

print("\nMissing values in inspected rows:")
missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    print("None")
else:
    print(missing.to_string())

print("\nStore information missing:")
print(f"Missing city: {df['city'].isna().sum()}")
print(f"Missing store type: {df['type'].isna().sum()}")

print("\nVerification completed.")
