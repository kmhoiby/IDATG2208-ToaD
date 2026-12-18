
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATASET = "california_housing"

RESULTS = ROOT / "results" / DATASET / "baseline"
OUTPUT = ROOT / "figures" / DATASET / "baseline"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / f"{DATASET}_combined.csv")

# Select the standard LightGBM models.
baseline = df[df["model"] == "LightGBM"].copy()

# Select ToaD models without penalties.
toad = df[
    (df["model"] == "ToaD")
    & (df["tinygbdt_penalty_feature"] == 0)
    & (df["tinygbdt_penalty_split"] == 0)
].copy()

# Match models with identical configurations.
paired = baseline.merge(
    toad,
    on=["seed", "max_trees", "max_depth"],
    suffixes=("_baseline", "_toad"),
    validate="one_to_one",
)

if len(paired) != 75:
    raise ValueError("Expected 75 matched model pairs")

# Convert memory from bits to KiB.
paired["baseline_memory_kib"] = (
    paired["memory_bits_baseline"] / (8 * 1024)
)

paired["toad_memory_kib"] = (
    paired["memory_bits_toad"] / (8 * 1024)
)

# Calculate compression and RMSE differences.
paired["compression_factor"] = (
    paired["memory_bits_baseline"]
    / paired["memory_bits_toad"]
)

paired["size_reduction_pct"] = (
    1
    - paired["memory_bits_toad"]
    / paired["memory_bits_baseline"]
) * 100

paired["rmse_difference"] = (
    paired["rmse_toad"] - paired["rmse_baseline"]
)

# Average each configuration across five seeds.
summary = (
    paired.groupby(
        ["max_trees", "max_depth"],
        as_index=False,
    )
    .agg(
        baseline_memory_kib=("baseline_memory_kib", "mean"),
        toad_memory_kib=("toad_memory_kib", "mean"),
        mean_compression_factor=("compression_factor", "mean"),
        mean_rmse_difference=("rmse_difference", "mean"),
    )
)

plt.figure(figsize=(7, 6))

# Plot each tree depth separately.
for depth, group in summary.groupby("max_depth"):
    plt.scatter(
        group["baseline_memory_kib"],
        group["toad_memory_kib"],
        label=f"Depth = {depth}",
        s=50,
    )

# Reference line: identical memory consumption.
lower = min(
    summary["baseline_memory_kib"].min(),
    summary["toad_memory_kib"].min(),
)

upper = max(
    summary["baseline_memory_kib"].max(),
    summary["toad_memory_kib"].max(),
)

plt.plot(
    [lower, upper],
    [lower, upper],
    color="black",
    linestyle="--",
    label="Equal memory",
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Mean LightGBM model memory (KiB)")
plt.ylabel("Mean ToaD model memory (KiB)")
plt.title("California Housing - Compact representation")

plt.legend()
plt.grid(True, alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "housing_compact_representation.png",
    dpi=300,
)

plt.savefig(
    OUTPUT / "housing_compact_representation.pdf"
)

plt.close()

print("Matched model pairs:", len(paired))
print("Model configurations:", len(summary))

print(
    "Mean compression factor:",
    paired["compression_factor"].mean(),
)

print(
    "Mean size reduction (%):",
    paired["size_reduction_pct"].mean(),
)

print(
    "Mean RMSE difference:",
    paired["rmse_difference"].mean(),
)

print(
    "Maximum absolute RMSE difference:",
    paired["rmse_difference"].abs().max(),
)

print("Figures saved to:", OUTPUT)
