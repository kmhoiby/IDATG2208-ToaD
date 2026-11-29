from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "covertype_combined.csv")

keys = ["seed", "max_trees", "max_depth"]

baseline = df[df["model_type"] == "LightGBM"].copy()
toad = df[df["model_type"] == "ToaD"].copy()

paired = toad.merge(
    baseline,
    on=keys,
    suffixes=("_toad", "_baseline"),
    validate="many_to_one"
)

# Compare models with the same seed, tree count and depth.
paired["size_reduction_pct"] = (
    1 - paired["lgb_bits_toad"] / paired["lgb_bits_baseline"]
) * 100

paired["auc_difference"] = paired["auc_toad"] - paired["auc_baseline"]
paired["accuracy_difference"] = (
    paired["accuracy_toad"] - paired["accuracy_baseline"]
)

# First average across tree counts and depths within each seed.
per_seed = (
    paired.groupby([
        "tinygbdt_penalty_feature_toad",
        "tinygbdt_penalty_split_toad",
        "seed"
    ], as_index=False)
    .agg(
        size_reduction_pct=("size_reduction_pct", "mean"),
        auc_difference=("auc_difference", "mean"),
        accuracy_difference=("accuracy_difference", "mean")
    )
)

# Then calculate the mean and standard deviation over five seeds.
summary = (
    per_seed.groupby([
        "tinygbdt_penalty_feature_toad",
        "tinygbdt_penalty_split_toad"
    ])
    .agg(
        mean_size_reduction_pct=("size_reduction_pct", "mean"),
        std_size_reduction_pct=("size_reduction_pct", "std"),
        mean_auc_difference=("auc_difference", "mean"),
        std_auc_difference=("auc_difference", "std"),
        mean_accuracy_difference=("accuracy_difference", "mean"),
        std_accuracy_difference=("accuracy_difference", "std")
    )
    .reset_index()
    .sort_values("mean_size_reduction_pct", ascending=False)
)

summary.to_csv(ROOT / "penalty_comparison.csv", index=False)

print("Penalty combinations:", len(summary))
print("\nTop 10 combinations by average size reduction:")
print(summary.head(10).round(6).to_string(index=False))