from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "daily_sales_features.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_END = pd.Timestamp("2017-07-31")
VALIDATION_START = pd.Timestamp("2017-08-01")
VALIDATION_END = pd.Timestamp("2017-08-15")

print("Loading feature dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

print("Creating chronological split...")
train_df = df[df["date"] <= TRAIN_END].copy()
validation_df = df[
    (df["date"] >= VALIDATION_START) &
    (df["date"] <= VALIDATION_END)
].copy()

train_path = OUTPUT_DIR / "train_features.csv"
validation_path = OUTPUT_DIR / "validation_features.csv"

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)

print("\nTime-based split completed.")
print("-" * 45)
print(f"Training rows: {len(train_df):,}")
print(
    f"Training dates: {train_df['date'].min().date()} "
    f"to {train_df['date'].max().date()}"
)
print(f"\nValidation rows: {len(validation_df):,}")
print(
    f"Validation dates: {validation_df['date'].min().date()} "
    f"to {validation_df['date'].max().date()}"
)
print(f"\nTraining file: {train_path}")
print(f"Validation file: {validation_path}")
print("\nNo random shuffling was used.")
