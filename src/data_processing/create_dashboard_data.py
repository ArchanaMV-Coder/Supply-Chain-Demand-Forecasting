
from pathlib import Path

import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "daily_sales_features.csv"

DAILY_OUTPUT = PROCESSED_DIR / "dashboard_daily_sales.csv"
FAMILY_OUTPUT = PROCESSED_DIR / "dashboard_daily_family_sales.csv"
STORE_OUTPUT = PROCESSED_DIR / "dashboard_daily_store_sales.csv"

CHUNK_SIZE = 250_000

# Store partial aggregations from each chunk
daily_parts = []
family_parts = []
store_parts = []

print("Starting dashboard data preparation...")
print("The original dataset will remain unchanged.")

reader = pd.read_csv(
    INPUT_PATH,
    usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
    chunksize=CHUNK_SIZE
)

for chunk_number, chunk in enumerate(reader, start=1):

    print(f"Processing chunk {chunk_number}...")

    # Overall daily sales
    daily = (
        chunk.groupby("date", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            total_promotions=("onpromotion", "sum")
        )
    )
    daily_parts.append(daily)

    # Daily sales by product family
    family = (
        chunk.groupby(["date", "family"], as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            total_promotions=("onpromotion", "sum")
        )
    )
    family_parts.append(family)

    # Daily sales by store
    store = (
        chunk.groupby(["date", "store_nbr"], as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            total_promotions=("onpromotion", "sum")
        )
    )
    store_parts.append(store)


print("\nCombining partial aggregations...")

# Combine chunk results and aggregate again
daily_final = (
    pd.concat(daily_parts, ignore_index=True)
    .groupby("date", as_index=False)
    .sum(numeric_only=True)
    .sort_values("date")
)

family_final = (
    pd.concat(family_parts, ignore_index=True)
    .groupby(["date", "family"], as_index=False)
    .sum(numeric_only=True)
    .sort_values(["date", "family"])
)

store_final = (
    pd.concat(store_parts, ignore_index=True)
    .groupby(["date", "store_nbr"], as_index=False)
    .sum(numeric_only=True)
    .sort_values(["date", "store_nbr"])
)

# Save compact files
daily_final.to_csv(DAILY_OUTPUT, index=False)
family_final.to_csv(FAMILY_OUTPUT, index=False)
store_final.to_csv(STORE_OUTPUT, index=False)

print("\nDashboard data preparation completed!")

print("\nOutput file details:")
print(f"Daily sales: {len(daily_final):,} rows")
print(f"Daily family sales: {len(family_final):,} rows")
print(f"Daily store sales: {len(store_final):,} rows")

print("\nSaved files:")
print(DAILY_OUTPUT)
print(FAMILY_OUTPUT)
print(STORE_OUTPUT)
