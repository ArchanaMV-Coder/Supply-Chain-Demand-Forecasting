from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("Loading store information...")
stores = pd.read_csv(RAW_DIR / "stores.csv")

print("Loading oil prices...")
oil = pd.read_csv(RAW_DIR / "oil.csv")
oil["date"] = pd.to_datetime(oil["date"])
oil = oil.sort_values("date")
oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(limit_direction="both")

print("Saving cleaned supporting datasets...")
stores.to_csv(PROCESSED_DIR / "stores_clean.csv", index=False)
oil.to_csv(PROCESSED_DIR / "oil_clean.csv", index=False)

print("\nPreprocessing summary")
print("-" * 40)
print(f"Stores saved: {len(stores):,}")
print(f"Oil records saved: {len(oil):,}")
print(f"Missing oil prices remaining: {oil['dcoilwtico'].isna().sum():,}")

print("\nSupporting datasets prepared successfully.")
