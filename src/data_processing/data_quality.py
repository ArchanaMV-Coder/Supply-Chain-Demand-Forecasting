from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

FILES = [
    "train.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
    "test.csv",
]

for filename in FILES:
    path = DATA_DIR / filename

    print("\n" + "=" * 65)
    print(f"DATA QUALITY REPORT: {filename}")
    print("=" * 65)

    if not path.exists():
        print("File not found!")
        continue

    df = pd.read_csv(path)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        print(f"Start date: {dates.min().date()}")
        print(f"End date:   {dates.max().date()}")
        print(f"Invalid dates: {dates.isna().sum():,}")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    print("\nMissing values:")
    if missing.empty:
        print("None")
    else:
        for column, count in missing.items():
            percentage = count / len(df) * 100
            print(f"{column}: {count:,} ({percentage:.2f}%)")

    if filename == "train.csv":
        print("\nSales summary:")
        print(df["sales"].describe().to_string())
        print(f"Zero-sales rows: {(df['sales'] == 0).sum():,}")
        print(f"Negative-sales rows: {(df['sales'] < 0).sum():,}")

print("\nComplete data-quality check finished.")
