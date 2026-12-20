# AI assistance (ChatGPT):
# Assisted with visualisation of memory-performance comparisons between
# LightGBM, ToaD and the textbook-based baseline.
# See the AI declaration in the report appendix.

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BOOK_PATH = ROOT / "results/covtype/book_baseline/covtype_book_baseline_combined.csv"
ORIGINAL_PATH = ROOT / "results/covtype/baseline/covtype_combined.csv"

OUTPUT_DIR = ROOT / "figures/covtype/book_baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load existing experiment results.
book = pd.read_csv(BOOK_PATH)
original = pd.read_csv(ORIGINAL_PATH)


# Average each Book baseline configuration across five seeds.
book_summary = (
    book.groupby(
        ["learning_rate", "max_depth", "n_selected_features"]
    )
    .agg(
        accuracy=("accuracy", "mean"),
        roc_auc=("roc_auc", "mean"),
        memory_bits=("memory_bits", "mean"),
    )
    .reset_index()
)


# Average original LightGBM configurations.
lgb = original[original["model"] == "LightGBM"]

lgb_summary = (
    lgb.groupby(["no_trees", "max_depth"])
    .agg(
        accuracy=("accuracy", "mean"),
        roc_auc=("roc_auc", "mean"),
        memory_bits=("lgb_bits", "mean"),
    )
    .reset_index()
)


# Average ToaD configurations without combining different penalties.
toad = original[original["model"] == "ToaD"]

toad_summary = (
    toad.groupby([
        "no_trees",
        "max_depth",
        "tinygbdt_penalty_feature",
        "tinygbdt_penalty_split",
    ])
    .agg(
        accuracy=("accuracy", "mean"),
        roc_auc=("roc_auc", "mean"),
        memory_bits=("our_bits", "mean"),
    )
    .reset_index()
)


# Convert estimated model size from bits to KiB.
for df in [book_summary, lgb_summary, toad_summary]:
    df["memory_kib"] = df["memory_bits"] / 8192


# Plot accuracy against estimated model size.
fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    toad_summary["memory_kib"],
    toad_summary["accuracy"],
    label="ToaD",
    alpha=0.35,
    s=18,
)

ax.scatter(
    lgb_summary["memory_kib"],
    lgb_summary["accuracy"],
    label="LightGBM",
    s=65,
    marker="s",
)

ax.scatter(
    book_summary["memory_kib"],
    book_summary["accuracy"],
    label="Book baseline",
    s=65,
    marker="^",
)

ax.set_xlabel("Estimated model size (KiB)")
ax.set_ylabel("Test accuracy")
ax.set_title("Covertype: Accuracy vs. estimated model size")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        OUTPUT_DIR / f"accuracy_vs_memory.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

# Save a zoomed version for easier comparison.
ax.set_xlim(0, 250)
fig.savefig(OUTPUT_DIR / "accuracy_vs_memory_zoom.png", dpi=300, bbox_inches="tight")
fig.savefig(OUTPUT_DIR / "accuracy_vs_memory_zoom.pdf", bbox_inches="tight")

plt.close(fig)

# Plot ROC AUC against estimated model size.
fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    toad_summary["memory_kib"],
    toad_summary["roc_auc"],
    label="ToaD",
    alpha=0.35,
    s=18,
)

ax.scatter(
    lgb_summary["memory_kib"],
    lgb_summary["roc_auc"],
    label="LightGBM",
    s=65,
    marker="s",
)

ax.scatter(
    book_summary["memory_kib"],
    book_summary["roc_auc"],
    label="Book baseline",
    s=65,
    marker="^",
)

ax.set_xlabel("Estimated model size (KiB)")
ax.set_ylabel("Test ROC AUC")
ax.set_title("Covertype: ROC AUC vs. estimated model size")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        OUTPUT_DIR / f"roc_auc_vs_memory.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

# Save a zoomed version.
ax.set_xlim(0, 250)
ax.set_title("Covertype: ROC AUC vs. model size (0–250 KiB)")

for extension in ["png", "pdf"]:
    fig.savefig(
        OUTPUT_DIR / f"roc_auc_vs_memory_zoom.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)

print(f"Book baseline configurations: {len(book_summary)}")
print(f"LightGBM configurations: {len(lgb_summary)}")
print(f"ToaD configurations: {len(toad_summary)}")
print(f"Figures saved to: {OUTPUT_DIR}")
