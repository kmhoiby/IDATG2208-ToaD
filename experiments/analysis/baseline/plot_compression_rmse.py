
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATASET = "california_housing"

RESULTS = ROOT / "results" / DATASET / "baseline"
OUTPUT = ROOT / "figures" / DATASET / "baseline"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RESULTS / f"{DATASET}_penalty_comparison.csv"
)

plt.figure(figsize=(8, 5))

# Plot each threshold penalty as a separate group.
for threshold, group in df.groupby(
    "tinygbdt_penalty_split_toad"
):
    plt.scatter(
        group["mean_size_reduction_pct"],
        group["mean_rmse_difference"],
        label=f"TP = {threshold:g}",
        alpha=0.8,
        s=40,
    )

# Reference line: no change in RMSE.
plt.axhline(
    y=0,
    color="black",
    linestyle="--",
    linewidth=1,
)

plt.xlabel("Mean model memory reduction (%)")
plt.ylabel("Mean RMSE difference (ToaD - LightGBM)")
plt.title("California Housing - Compression vs. RMSE")

plt.legend(title="Threshold penalty")
plt.grid(True, alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "compression_vs_rmse.png",
    dpi=300,
)

plt.savefig(
    OUTPUT / "compression_vs_rmse.pdf"
)

plt.close()

print("Penalty combinations:", len(df))
print("Figures saved to:", OUTPUT)
