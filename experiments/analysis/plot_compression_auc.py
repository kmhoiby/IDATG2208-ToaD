
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "covertype_combined.csv")

# Match ToaD models with equivalent LightGBM baselines.
keys = ["seed", "max_trees", "max_depth"]

toad = df[df["model_type"] == "ToaD"].copy()
baseline = df[df["model_type"] == "LightGBM"].copy()

paired = toad.merge(
    baseline,
    on=keys,
    suffixes=("_toad", "_baseline"),
    validate="many_to_one"
)

assert len(paired) == 2700, "Unexpected number of model pairs"

# Compare estimated representation sizes.
# These are theoretical estimates, not measured RAM usage.
paired["compression_pct"] = (
    1 - paired["our_bits_toad"] / paired["lgb_bits_baseline"]
) * 100

paired["auc_difference"] = (
    paired["auc_toad"] - paired["auc_baseline"]
)

penalties = [
    "tinygbdt_penalty_feature_toad",
    "tinygbdt_penalty_split_toad"
]

# Average over tree counts and depths within each seed.
per_seed = (
    paired.groupby(penalties + ["seed"], as_index=False)
    .agg(
        compression=("compression_pct", "mean"),
        auc_diff=("auc_difference", "mean")
    )
)

# Calculate mean and variation over the five seeds.
summary = (
    per_seed.groupby(penalties)
    .agg(
        compression_mean=("compression", "mean"),
        compression_std=("compression", "std"),
        auc_mean=("auc_diff", "mean"),
        auc_std=("auc_diff", "std"),
        seeds=("seed", "nunique")
    )
    .reset_index()
)

assert len(summary) == 36
assert (summary["seeds"] == 5).all()

# 95% confidence interval using Student's t distribution.
ci_factor = 2.776 / np.sqrt(5)

fig, ax = plt.subplots(figsize=(8, 5.5))

ax.errorbar(
    summary["compression_mean"],
    summary["auc_mean"],
    xerr=ci_factor * summary["compression_std"],
    yerr=ci_factor * summary["auc_std"],
    fmt="o",
    markersize=5,
    capsize=2,
    alpha=0.65,
    linestyle="none",
    label="ToaD penalty combinations"
)

# Reference line: no difference in AUC.
ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1,
    label="Equal AUC to LightGBM"
)

# Highlight selected configurations.
selected_penalties = [(0, 0), (4, 0), (4, 1)]

for fp, tp in selected_penalties:
    point = summary[
        (summary[penalties[0]] == fp)
        & (summary[penalties[1]] == tp)
    ]

    if not point.empty:
        x = point["compression_mean"].iloc[0]
        y = point["auc_mean"].iloc[0]

        ax.annotate(
            f"fp={fp}, tp={tp}",
            (x, y),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=8
        )

ax.set_xlabel("Estimated representation size reduction (%)")
ax.set_ylabel("AUC difference (ToaD - LightGBM)")
ax.set_title("Covertype: Compression vs. AUC Trade-off")

ax.grid(True, alpha=0.2)
ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    FIGURES / "compression_vs_auc.pdf",
    bbox_inches="tight"
)
fig.savefig(
    FIGURES / "compression_vs_auc.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Figures saved successfully")
print("Matched models:", len(paired))
print("Penalty combinations:", len(summary))

print("\nCompression range (%):")
print(
    summary["compression_mean"]
    .agg(["min", "max"])
    .round(2)
)

print("\nAUC difference range:")
print(
    summary["auc_mean"]
    .agg(["min", "max"])
    .round(6)
)
