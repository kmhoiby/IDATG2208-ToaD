
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

parser = argparse.ArgumentParser()
parser.add_argument(
    "dataset",
    choices=["california_housing", "covtype"]
)
args = parser.parse_args()
dataset = args.dataset

# Locate the combined results for the selected dataset.
result_dir = RESULTS / dataset / "baseline"

df = pd.read_csv(result_dir / f"{dataset}_combined.csv")

keys = ["seed", "max_trees", "max_depth"]

baseline = df[df["model"] == "LightGBM"].copy()
toad = df[df["model"] == "ToaD"].copy()

paired = toad.merge(
    baseline,
    on=keys,
    suffixes=("_toad", "_baseline"),
    validate="many_to_one"
)

# Verify that every ToaD model has a matching baseline
if len(paired) != len(toad):
    raise ValueError("Missing matching baseline models")

# Compare compressed ToaD memory with LightGBM memory
paired["size_reduction_pct"] = (
    1 - paired["memory_bits_toad"]
    / paired["memory_bits_baseline"]
) * 100

# Compare conventional model sizes before compact encoding
paired["lgb_size_reduction_pct"] = (
    1 - paired["lgb_bits_toad"]
    / paired["lgb_bits_baseline"]
) * 100

metrics = [
    "size_reduction_pct",
    "lgb_size_reduction_pct"
]

# Dataset-specific performance metrics
if dataset == "california_housing":
    paired["rmse_difference"] = (
        paired["rmse_toad"] - paired["rmse_baseline"]
    )

    paired["r2_difference"] = (
        paired["r2_toad"] - paired["r2_baseline"]
    )

    metrics += ["rmse_difference", "r2_difference"]

elif dataset == "covtype":
    paired["auc_difference"] = (
        paired["roc_auc_toad"]
        - paired["roc_auc_baseline"]
    )

    paired["accuracy_difference"] = (
        paired["accuracy_toad"]
        - paired["accuracy_baseline"]
    )

    metrics += ["auc_difference", "accuracy_difference"]

penalty_columns = [
    "tinygbdt_penalty_feature_toad",
    "tinygbdt_penalty_split_toad"
]

# First average across tree counts and depths within each seed
per_seed = (
    paired.groupby(
        penalty_columns + ["seed"],
        as_index=False
    )[metrics]
    .mean()
)

# Then calculate mean and standard deviation across seeds
aggregations = {}

for metric in metrics:
    aggregations[f"mean_{metric}"] = (metric, "mean")
    aggregations[f"std_{metric}"] = (metric, "std")

summary = (
    per_seed.groupby(penalty_columns)
    .agg(**aggregations)
    .reset_index()
    .sort_values(
        "mean_size_reduction_pct",
        ascending=False
    )
)

output_file = result_dir / f"{dataset}_penalty_comparison.csv"
summary.to_csv(output_file, index=False)

print(f"Results saved to: {output_file}")
print("Penalty combinations:", len(summary))
print("\nTop 10 combinations by average size reduction:")
print(summary.head(10).round(6).to_string(index=False))
