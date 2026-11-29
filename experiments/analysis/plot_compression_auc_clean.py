from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Paths
analysis_dir = Path("experiments/analysis")
figures_dir = analysis_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

csv_path = analysis_dir / "penalty_comparison.csv"
df = pd.read_csv(csv_path)


rename_map = {
    "compression_mean": "mean_size_reduction_pct",
    "compression_std": "std_size_reduction_pct",
    "auc_mean": "mean_auc_difference",
    "auc_std": "std_auc_difference",
}
df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

required_cols = [
    "tinygbdt_penalty_feature_toad",
    "tinygbdt_penalty_split_toad",
    "mean_size_reduction_pct",
    "std_size_reduction_pct",
    "mean_auc_difference",
    "std_auc_difference",
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Mangler kolonner i penalty_comparison.csv: {missing}")

# Lag pene labels
df["label"] = df.apply(
    lambda row: f"fp={row['tinygbdt_penalty_feature_toad']:g}, tp={row['tinygbdt_penalty_split_toad']:g}",
    axis=1,
)


baseline_like = df[
    (df["tinygbdt_penalty_feature_toad"] == 0.0)
    & (df["tinygbdt_penalty_split_toad"] == 0.0)
]

top_compression = df.sort_values("mean_size_reduction_pct", ascending=False)

selected = pd.concat(
    [
        baseline_like.head(1),
        top_compression[
            ~(
                (top_compression["tinygbdt_penalty_feature_toad"] == 0.0)
                & (top_compression["tinygbdt_penalty_split_toad"] == 0.0)
            )
        ].head(7),
    ],
    ignore_index=True,
).drop_duplicates(subset=["tinygbdt_penalty_feature_toad", "tinygbdt_penalty_split_toad"])


selected = selected.sort_values("mean_size_reduction_pct", ascending=True).reset_index(drop=True)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
y = list(range(len(selected)))

# Venstre: komprimering
axes[0].errorbar(
    selected["mean_size_reduction_pct"],
    y,
    xerr=selected["std_size_reduction_pct"],
    fmt="o",
    capsize=4,
)
axes[0].set_yticks(y)
axes[0].set_yticklabels(selected["label"])
# Compare the LightGBM-style size estimates, not the compact ToaD representation.
axes[0].set_xlabel("Reduction in LightGBM-style size estimate (%)")
axes[0].set_title("Compression")
axes[0].grid(True, axis="x", alpha=0.3)

# Høyre: AUC-forskjell
axes[1].errorbar(
    selected["mean_auc_difference"],
    y,
    xerr=selected["std_auc_difference"],
    fmt="o",
    capsize=4,
)
axes[1].axvline(0, linestyle="--", linewidth=1)
axes[1].set_xlabel("AUC difference (ToaD - LightGBM)")
axes[1].set_title("Predictive performance")
axes[1].grid(True, axis="x", alpha=0.3)

fig.suptitle("Covertype: Selected ToaD penalty combinations", fontsize=14)
fig.tight_layout()

png_path = figures_dir / "compression_auc_clean.png"
pdf_path = figures_dir / "compression_auc_clean.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")

print("Figures saved successfully")
print(png_path)
print(pdf_path)
print("\nSelected combinations:")
print(
    selected[
        [
            "label",
            "mean_size_reduction_pct",
            "std_size_reduction_pct",
            "mean_auc_difference",
            "std_auc_difference",
        ]
    ].to_string(index=False)
)