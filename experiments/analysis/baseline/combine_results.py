# AI assistance (ChatGPT):
# Assisted with validation and aggregation of baseline results across
# datasets and seeds.
# See the AI declaration in the report appendix.

import numpy as np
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

def load_seed_results(dataset, seed):
    """Load integrated results or adapt legacy Covertype results."""
    seed_dir = RESULTS / f"seed_{seed}"
    csv_path = seed_dir / dataset / "results.csv"

    if csv_path.is_file():
        print(f"Loading integrated results: {csv_path}")
        return pd.read_csv(csv_path)

    if dataset != "covtype":
        raise FileNotFoundError(f"Missing results: {csv_path}")

    frames = []

    for folder, model_type, expected in [
        ("covtype", "ToaD", 540),
        ("covtype-baseline", "LightGBM", 15),
    ]:
        legacy_path = seed_dir / folder / "last.csv"

        if not legacy_path.is_file():
            raise FileNotFoundError(
                f"Missing legacy results: {legacy_path}"
            )

        print(f"Loading legacy results: {legacy_path}")

        df = pd.read_csv(legacy_path)

        if len(df) != expected:
            raise ValueError(
                f"Expected {expected} models in {legacy_path}, "
                f"found {len(df)}"
            )

        df = df.rename(columns={"auc": "roc_auc"})
        df["seed"] = seed
        df["model"] = model_type
        df["rmse"] = np.nan

        if model_type == "ToaD":
            df["memory_bits"] = df["our_bits"]
        else:
            df["memory_bits"] = df["lgb_bits"]

            # ToaD-specific measurements are unavailable for LightGBM.
            df[["our_bits", "no_features", "no_thresholds"]] = np.nan

        frames.append(df)

    return pd.concat(frames, ignore_index=True)

all_results = []

for seed in seeds:
    df = load_seed_results(dataset, seed)

    # Verify the seed stored in the model results.
    if not df["seed"].eq(seed).all():
        raise ValueError(f"Incorrect seed for {dataset}, seed {seed}")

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

    # Validate dataset-specific performance and memory measurements.
    metrics = (
        ["accuracy", "roc_auc", "memory_bits"]
        if dataset == "covtype"
        else ["rmse", "r2", "memory_bits"]
    )

    if not np.isfinite(df[metrics].to_numpy(dtype=float)).all():
        raise ValueError(
            f"Invalid measurements for {dataset}, seed {seed}"
        )

    if not df["memory_bits"].gt(0).all():
        raise ValueError(
            f"Invalid model memory for {dataset}, seed {seed}"
        )

    if dataset == "covtype":
        for metric in ["accuracy", "roc_auc"]:
            if not df[metric].between(0, 1).all():
                raise ValueError(
                    f"Invalid {metric} for seed {seed}"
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
