from pathlib import Path
import pandas as pd

# Paths relative to the analysis folder
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = Path(__file__).resolve().parent

all_results = []

for seed in [42, 43, 44, 45, 46]:
    for folder, model_type, expected in [
        ("covtype", "ToaD", 540),
        ("covtype-baseline", "LightGBM", 15),
    ]:
        csv_path = RESULTS / f"seed_{seed}" / folder / "last.csv"

        df = pd.read_csv(csv_path)

        # Verify that each experiment contains all expected models
        if len(df) != expected:
            raise ValueError(
                f"Seed {seed}, {model_type}: "
                f"Expected {expected} models, found {len(df)}"
            )

        # Identify the seed and model type for each result
        df["seed"] = seed
        df["model_type"] = model_type

        all_results.append(df)

# Combine all experiments into one table
combined = pd.concat(all_results, ignore_index=True)

# Save the combined results without changing the original files
output_file = OUTPUT / "covertype_combined.csv"
combined.to_csv(output_file, index=False)

print(f"Combined results saved to: {output_file}")
print(f"Total models: {len(combined)}")
print("\nModels by type:")
print(combined.groupby("model_type").size())
print("\nModels by seed:")
print(combined.groupby("seed").size())