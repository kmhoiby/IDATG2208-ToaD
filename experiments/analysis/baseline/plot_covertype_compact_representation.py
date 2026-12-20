# AI assistance (ChatGPT):
# Assisted with visualisation of the contribution of the compact model
# representation.
# See the AI declaration in the report appendix.


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "covtype" / "baseline"
FIGURES = ROOT / "figures" / "covtype" / "baseline"
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "covtype_combined.csv")

# Match ToaD models with equivalent LightGBM baselines.
keys = ["seed", "max_trees", "max_depth"]

toad = df[df["model"] == "ToaD"].copy()
baseline = df[df["model"] == "LightGBM"].copy()

paired = toad.merge(
    baseline,
    on=keys,
    suffixes=("_toad", "_baseline"),
    validate="many_to_one"
)

assert len(paired) == 2700

# Compare the two theoretical model representations.
paired["reduction_pct"] = (
    1 - paired["our_bits_toad"] / paired["lgb_bits_baseline"]
) * 100

paired["auc_diff"] = (
    paired["roc_auc_toad"] - paired["roc_auc_baseline"]
)

penalties = [
    "tinygbdt_penalty_feature_toad",
    "tinygbdt_penalty_split_toad"
]

# Average over tree counts and depths for each seed.
per_seed = (
    paired.groupby(penalties + ["seed"], as_index=False)
    .agg(
        reduction=("reduction_pct", "mean"),
        auc_diff=("auc_diff", "mean")
    )
)

# Calculate means and standard deviations across five seeds.
summary = (
    per_seed.groupby(penalties)
    .agg(
        reduction_mean=("reduction", "mean"),
        reduction_std=("reduction", "std"),
        auc_mean=("auc_diff", "mean"),
        auc_std=("auc_diff", "std")
    )
    .reset_index()
)

# Select the no-penalty configuration and seven representative settings.
no_penalty = summary[
    (summary[penalties[0]] == 0)
    & (summary[penalties[1]] == 0)
]

top = summary[
    ~(
        (summary[penalties[0]] == 0)
        & (summary[penalties[1]] == 0)
    )
].nlargest(7, "reduction_mean")

selected = pd.concat([no_penalty, top], ignore_index=True)

selected["label"] = selected.apply(
    lambda r: f"fp={r[penalties[0]]:g}, tp={r[penalties[1]]:g}",
    axis=1
)

selected = selected.sort_values("reduction_mean").reset_index(drop=True)

# Create two panels with shared penalty labels.
#Our critical value for a 95% confidence interval with five seeds
ci_factor = 2.776 / np.sqrt(5)
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
y = np.arange(len(selected))

axes[0].errorbar(
    selected["reduction_mean"],
    y,
    xerr=ci_factor * selected["reduction_std"],
    fmt="o",
    capsize=4
)
axes[0].set_yticks(y)
axes[0].set_yticklabels(selected["label"])
axes[0].set_xlabel("Estimated representation reduction (%)")
axes[0].set_title("Compact representation")
axes[0].grid(axis="x", alpha=0.25)

axes[1].errorbar(
    selected["auc_mean"],
    y,
    xerr=ci_factor * selected["auc_std"],
    fmt="o",
    capsize=4
)
axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
axes[1].set_xlabel("AUC difference (ToaD - LightGBM)")
axes[1].set_title("Predictive performance")
axes[1].grid(axis="x", alpha=0.25)

fig.suptitle(
    "Covertype: Compact ToaD Representation vs. LightGBM",
    fontsize=13
)
fig.tight_layout()

fig.savefig(
    FIGURES / "compact_representation.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    FIGURES / "compact_representation.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("Figure saved successfully")
print("Matched models:", len(paired))
print("Selected combinations:", len(selected))
print()
print(
    selected[["label", "reduction_mean", "auc_mean"]]
    .round(5)
    .to_string(index=False)
)
