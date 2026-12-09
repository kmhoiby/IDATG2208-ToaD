
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATASET = "california_housing"

RESULTS = ROOT / "results" / DATASET / "baseline"
OUTPUT = ROOT / "figures" / DATASET / "baseline"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / f"{DATASET}_combined.csv")

# Convert model memory from bits to KiB.
df["memory_kib"] = df["memory_bits"] / (8 * 1024)

# Group identical configurations across the five seeds.
configuration_columns = [
    "model",
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
]

summary = (
    df.groupby(configuration_columns, as_index=False)
    .agg(
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_memory_kib=("memory_kib", "mean"),
        std_memory_kib=("memory_kib", "std"),
        n_seeds=("seed", "nunique"),
    )
)

# Ensure every configuration contains all five seeds.
if not summary["n_seeds"].eq(5).all():
    raise ValueError("Some configurations are missing seeds")

baseline = summary[summary["model"] == "LightGBM"]
toad = summary[summary["model"] == "ToaD"]

plt.figure(figsize=(8, 5))

plt.scatter(
    toad["mean_memory_kib"],
    toad["mean_rmse"],
    label="ToaD",
    alpha=0.5,
    s=20,
)

plt.scatter(
    baseline["mean_memory_kib"],
    baseline["mean_rmse"],
    label="LightGBM",
    marker="x",
    s=60,
)

plt.xscale("log")
plt.xlabel("Mean model memory (KiB)")
plt.ylabel("Mean test RMSE")
plt.title("California Housing - Five seeds")
plt.legend()
plt.grid(True, alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "rmse_vs_memory.png",
    dpi=300,
)

plt.savefig(
    OUTPUT / "rmse_vs_memory.pdf",
)

plt.close()

print("Model configurations:", len(summary))
print("LightGBM configurations:", len(baseline))
print("ToaD configurations:", len(toad))
print("Figures saved to:", OUTPUT)
