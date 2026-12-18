
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "covtype" / "baseline"
FIGURES = ROOT / "figures" / "covtype" / "baseline"
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "covtype_combined.csv")

# Estimated model representation size in KiB.
df["memory_kib"] = df["memory_bits"] / 8192

df["accuracy_pct"] = df["accuracy"] * 100

keys = ["max_trees", "max_depth"]

# Average each configuration over the five seeds.
toad = df[df["model"] == "ToaD"].copy()
baseline = df[df["model"] == "LightGBM"].copy()

toad_keys = keys + [
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split"
]

toad_summary = (
    toad.groupby(toad_keys)
    .agg(
        memory_mean=("memory_kib", "mean"),
        accuracy_mean=("accuracy_pct", "mean"),
        accuracy_std=("accuracy_pct", "std")
    )
    .reset_index()
)

baseline_summary = (
    baseline.groupby(keys)
    .agg(
        memory_mean=("memory_kib", "mean"),
        accuracy_mean=("accuracy_pct", "mean"),
        accuracy_std=("accuracy_pct", "std")
    )
    .reset_index()
)

# Highlight one selected ToaD penalty combination.
selected = toad_summary[
    (toad_summary["tinygbdt_penalty_feature"] == 4)
    & (toad_summary["tinygbdt_penalty_split"] == 1)
]

# 95% confidence interval for the mean across five seeds.
ci_factor = 2.776 / np.sqrt(5)

fig, ax = plt.subplots(figsize=(8, 5.5))

ax.scatter(
    toad_summary["memory_mean"],
    toad_summary["accuracy_mean"],
    s=16,
    alpha=0.20,
    color="steelblue",
    label="ToaD (all penalty combinations)"
)

ax.errorbar(
    selected["memory_mean"],
    selected["accuracy_mean"],
    yerr=ci_factor * selected["accuracy_std"],
    fmt="o",
    markersize=5,
    capsize=2,
    color="darkblue",
    label="ToaD (feature penalty=4, split penalty=1)"
)

ax.errorbar(
    baseline_summary["memory_mean"],
    baseline_summary["accuracy_mean"],
    yerr=ci_factor * baseline_summary["accuracy_std"],
    fmt="s",
    markersize=5,
    capsize=2,
    color="darkorange",
    label="LightGBM baseline"
)

ax.set_xscale("log")
# Model size is estimated, not measured RAM usage.
# ToaD uses our_bits; LightGBM uses lgb_bits.
# These estimates use different representation assumptions.
ax.set_xlabel("Estimated representation size (KiB)")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Covertype: Accuracy vs. Estimated Model Size")

ax.grid(True, alpha=0.2)
ax.legend(fontsize=8)
fig.tight_layout()

fig.savefig(FIGURES / "accuracy_vs_memory.pdf", bbox_inches="tight")
fig.savefig(FIGURES / "accuracy_vs_memory.png", dpi=300, bbox_inches="tight")

plt.close(fig)

print("Figure saved:")
print(FIGURES / "accuracy_vs_memory.pdf")
print(FIGURES / "accuracy_vs_memory.png")
print("ToaD configurations:", len(toad_summary))
print("Baseline configurations:", len(baseline_summary))
print("Highlighted ToaD configurations:", len(selected))
