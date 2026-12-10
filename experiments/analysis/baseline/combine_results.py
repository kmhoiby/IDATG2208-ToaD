
from pathlib import Path
from itertools import product
import argparse
import pandas as pd

# Paths relative to the analysis folder
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "analysis" / "results"

parser = argparse.ArgumentParser()
parser.add_argument(
    "dataset",
    choices=["california_housing", "covtype"]
)
args = parser.parse_args()
dataset = args.dataset

seeds = [42, 43, 44, 45, 46]
trees = [16, 32, 64, 128, 256]
depths = [2, 4, 8]
penalties = [0, 0.0625, 0.25, 1, 4, 16]

configuration_columns = [
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split"
]

expected_toad = set(product(
    trees, depths, penalties, penalties
))

expected_baseline = set(product(
    trees, depths, [0], [0]
))

all_results = []

for seed in seeds:
    csv_path = (
        RESULTS / f"seed_{seed}" / dataset / "results.csv"
    )

    df = pd.read_csv(csv_path)

    # Verify the seed stored in the model results
    if not df["seed"].eq(seed).all():
        raise ValueError(f"Incorrect seed in {csv_path}")

    if len(df) != 555:
        raise ValueError(
            f"Seed {seed}: Expected 555 models, found {len(df)}"
        )

    if df.duplicated(
        subset=["model"] + configuration_columns
    ).any():
        raise ValueError(
            f"Duplicate configurations for seed {seed}"
        )

    for model_type, expected in [
        ("ToaD", expected_toad),
        ("LightGBM", expected_baseline)
    ]:
        models = df[df["model"] == model_type]

        actual = set(
            models[configuration_columns]
            .itertuples(index=False, name=None)
        )

        if actual != expected:
            raise ValueError(
                f"Incorrect grid for seed {seed}, {model_type}"
            )

    all_results.append(df)

# Combine all experiments into one table
combined = pd.concat(all_results, ignore_index=True)

# Save without changing the original result files
# Create the dataset-specific output directory.
output_dir = OUTPUT / dataset / "baseline"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / f"{dataset}_combined.csv"
combined.to_csv(output_file, index=False)

print(f"Combined results saved to: {output_file}")
print(f"Total models: {len(combined)}")

print("\nModels by type:")
print(combined.groupby("model").size())

print("\nModels by seed:")
print(combined.groupby("seed").size())
