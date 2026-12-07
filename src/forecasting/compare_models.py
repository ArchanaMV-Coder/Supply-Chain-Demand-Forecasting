from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"

baseline_path = MODEL_DIR / "baseline_metrics.csv"
lag_path = MODEL_DIR / "lag_model_metrics.csv"

if not baseline_path.exists():
    raise FileNotFoundError(f"Missing file: {baseline_path}")

if not lag_path.exists():
    raise FileNotFoundError(f"Missing file: {lag_path}")

baseline = pd.read_csv(baseline_path)
lag_model = pd.read_csv(lag_path)

benchmark = pd.DataFrame([{
    "model": "Average-sales benchmark",
    "mae": 143.6369,
    "rmse": 506.7431,
}])

original = baseline[["model", "mae", "rmse"]]
improved = lag_model[["model", "mae", "rmse"]]

comparison = pd.concat(
    [benchmark, original, improved],
    ignore_index=True
)

comparison = comparison.sort_values("mae").reset_index(drop=True)
comparison["mae_rank"] = comparison.index + 1

output_path = MODEL_DIR / "model_comparison.csv"
comparison.to_csv(output_path, index=False)

print("Model comparison saved.")
print("-" * 60)
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nOutput: {output_path}")
