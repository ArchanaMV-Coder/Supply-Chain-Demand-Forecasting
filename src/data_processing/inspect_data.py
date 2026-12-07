from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

print("=" * 60)
print("SUPPLY CHAIN DEMAND FORECASTING - DATA INSPECTION")
print("=" * 60)

files = [
    "train.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
    "test.csv",
]

for filename in files:
    path = DATA_DIR / filename

    print(f"\n{'-' * 50}")
    print(f"FILE: {filename}")

    if not path.exists():
        print("File not found.")
        continue

    df = pd.read_csv(path, nrows=1000)

    print("Columns:", list(df.columns))
    print("Sample rows:", len(df))
    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    print("\nMissing values in inspected sample:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.any() else "None")

    if "date" in df.columns:
        print("\nDate range in inspected sample:")
        print("Start:", df["date"].min())
        print("End:  ", df["date"].max())

print("\nInspection complete!")
