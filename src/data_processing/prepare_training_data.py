from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

train_path = RAW_DIR / "train.csv"
stores_path = PROCESSED_DIR / "stores_clean.csv"
output_path = PROCESSED_DIR / "train_clean.csv"

print("Loading store information...")
stores = pd.read_csv(stores_path)

print("Processing sales data in chunks...")

chunk_size = 250_000
first_chunk = True
total_rows = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(train_path, chunksize=chunk_size),
    start=1
):
    chunk["date"] = pd.to_datetime(chunk["date"])

    chunk = chunk.merge(
        stores,
        on="store_nbr",
        how="left",
        validate="many_to_one"
    )

    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False
    total_rows += len(chunk)

    print(
        f"Processed chunk {chunk_number}: "
        f"{len(chunk):,} rows | Total: {total_rows:,}"
    )

print("\nTraining data preparation completed.")
print(f"Total rows saved: {total_rows:,}")
print(f"Output file: {output_path}")
print(f"Output file size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")
