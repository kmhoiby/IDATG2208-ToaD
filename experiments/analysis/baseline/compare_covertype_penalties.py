# AI assistance (ChatGPT):
# Assisted with comparison of predictive performance and estimated model
# storage across penalty configurations.
# See the AI declaration in the report appendix.


from pathlib import Path
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ANALYSIS_DIR / "results" / "covtype" / "baseline"

df = pd.read_csv(RESULTS_DIR / "covtype_combined.csv")

# Match models with the same seed, number of trees and depth.
keys = ["seed", "max_trees", "max_depth"]

baseline = df[df["model"] == "LightGBM"].copy()
toad = df[df["model"] == "ToaD"].copy()

paired = toad.merge(
    baseline,
    on=keys,
    suffixes=("_toad", "_baseline"),
    validate="many_to_one",
)

if len(paired) != 2700:
    raise ValueError(
        f"Expected 2700 matched ToaD models, found {len(paired)}"
    )

# Compare the LightGBM-style model size estimates.
paired["size_reduction_pct"] = (
    1 - paired["lgb_bits_toad"] / paired["lgb_bits_baseline"]
) * 100

# Compare predictive performance.
paired["auc_difference"] = (
    paired["roc_auc_toad"] - paired["roc_auc_baseline"]
)

paired["accuracy_difference"] = (
    paired["accuracy_toad"] - paired["accuracy_baseline"]
)

# Average over tree counts and depths within each seed.
penalties = [
    "tinygbdt_penalty_feature_toad",
    "tinygbdt_penalty_split_toad",
]

per_seed = (
    paired.groupby(penalties + ["seed"], as_index=False)
    .agg(
        size_reduction_pct=("size_reduction_pct", "mean"),
        auc_difference=("auc_difference", "mean"),
        accuracy_difference=("accuracy_difference", "mean"),
    )
)

# Summarize the results across five seeds.
summary = (
    per_seed.groupby(penalties)
    .agg(
        mean_size_reduction_pct=("size_reduction_pct", "mean"),
        std_size_reduction_pct=("size_reduction_pct", "std"),
        mean_auc_difference=("auc_difference", "mean"),
        std_auc_difference=("auc_difference", "std"),
        mean_accuracy_difference=("accuracy_difference", "mean"),
        std_accuracy_difference=("accuracy_difference", "std"),
    )
    .reset_index()
    .sort_values("mean_size_reduction_pct", ascending=False)
)

output_file = RESULTS_DIR / "covtype_penalty_comparison.csv"
summary.to_csv(output_file, index=False)

print("Matched ToaD models:", len(paired))
print("Penalty combinations:", len(summary))
print("Seeds:", per_seed["seed"].nunique())
print("\nTop 10 combinations:")
print(summary.head(10).round(6).to_string(index=False))
