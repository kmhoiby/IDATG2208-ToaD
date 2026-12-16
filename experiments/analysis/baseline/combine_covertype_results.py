
from pathlib import Path
import numpy as np
import pandas as pd

# Define project directories.
ANALYSIS_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ANALYSIS_DIR.parent / "results"
OUTPUT_DIR = ANALYSIS_DIR / "results" / "covtype" / "baseline"

all_results = []

for seed in [42, 43, 44, 45, 46]:
    for folder, model_type, expected in [
        ("covtype", "ToaD", 540),
        ("covtype-baseline", "LightGBM", 15),
    ]:
        csv_path = RESULTS_DIR / f"seed_{seed}" / folder / "last.csv"

        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing results: {csv_path}")

        df = pd.read_csv(csv_path)

        # Validate the number of models.
        if len(df) != expected:
            raise ValueError(
                f"Seed {seed}, {model_type}: "
                f"Expected {expected} models, found {len(df)}"
            )

        # Adapt the original results to the integrated structure.
        df = df.rename(columns={"auc": "roc_auc"})
        df["seed"] = seed
        df["model"] = model_type

        # Use the appropriate theoretical model representation.
        if model_type == "ToaD":
            df["memory_bits"] = df["our_bits"]
        else:
            df["memory_bits"] = df["lgb_bits"]

        if df[["accuracy", "roc_auc", "memory_bits"]].isna().any().any():
            raise ValueError(f"Missing measurements: {csv_path}")

        if not np.isfinite(df["memory_bits"]).all():
            raise ValueError(f"Invalid memory measurements: {csv_path}")

        all_results.append(df)

# Combine all reproduction results.
combined = pd.concat(all_results, ignore_index=True)

if len(combined) != 2775:
    raise ValueError("Expected 2775 models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_file = OUTPUT_DIR / "covtype_combined.csv"
combined.to_csv(output_file, index=False)

print("Combined results saved to:", output_file)
print("Total models:", len(combined))
print("\nModel types:")
print(combined["model"].value_counts())
print("\nModels per seed:")
print(combined.groupby("seed").size())
