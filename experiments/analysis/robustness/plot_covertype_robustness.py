# AI assistance (ChatGPT):
# Assisted with visualisation of classification performance, model storage
# and robustness trade-offs.
# See the AI declaration in the report appendix.


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Define input and output directories.
ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "results" / "covtype" / "robustness"
    / "covertype_robustness_combined.csv"
)

OUTPUT = ROOT / "figures" / "covtype" / "robustness"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]

MODEL_SIZES = [
    (32, 2, "Small"),
    (128, 4, "Medium"),
    (256, 8, "Large"),
]

# Use consistent colors and labels across all figures.
MODEL_STYLES = {
    "LightGBM": ("#333333", "x", "--"),
    "ToaD (no penalties)": ("#0072B2", "o", ":"),
    "ToaD (FP only)": ("#009E73", "s", "-"),
    "ToaD (TP only)": ("#E69F00", "^", "-."),
    "ToaD (FP + TP)": ("#CC79A7", "D", "--"),
}

EXPERIMENTS = {
    "noise_features": {
        "levels": [4, 8, 16],
        "xlabel": "Number of irrelevant features",
        "reference_level": 0,
    },
    "label_noise": {
        "levels": [10, 20],
        "xlabel": "Corrupted training labels (%)",
        "reference_level": 0,
    },
    "training_subset": {
        "levels": [10, 25, 50],
        "xlabel": "Retained training samples (%)",
        "reference_level": 100,
    },
    "distribution_shift": {
        "levels": [0, 1],
        "xlabel": "Wilderness-area scenario",
        "reference_level": 0,
    },
}


def get_variant(row):
    """Identify the LightGBM or ToaD model variant."""

    if row["model"] == "LightGBM":
        return "LightGBM"

    fp = row["tinygbdt_penalty_feature"]
    tp = row["tinygbdt_penalty_split"]

    if fp == 0 and tp == 0:
        return "ToaD (no penalties)"
    if fp > 0 and tp == 0:
        return "ToaD (FP only)"
    if fp == 0 and tp > 0:
        return "ToaD (TP only)"

    return "ToaD (FP + TP)"


def load_results():
    """Load and validate the combined robustness results."""
    df = pd.read_csv(INPUT)


    # Convert scenario levels to numeric values.
    df["level"] = df["level"].replace({
        "control": 0,
        "shift": 1,
    })
    df["level"] = pd.to_numeric(df["level"], errors="raise")


    if len(df) != 750:
        raise ValueError(f"Expected 750 results, found {len(df)}")

    required = [
        "accuracy_difference_pp",
        "auc_difference",
        "memory_bits",
    ]

    if not np.isfinite(df[required].to_numpy()).all():
        raise ValueError("Invalid or missing measurements")

    df["variant"] = df.apply(get_variant, axis=1)
    df["auc_difference_pp"] = df["auc_difference"] * 100
    df["memory_kib"] = df["memory_bits"] / 8192

    return df


def plot_robustness(df, experiment, metric, ylabel, suffix):
    """Plot model robustness across three model sizes."""

    settings = EXPERIMENTS[experiment]
    subset = df[df["experiment"] == experiment].copy()

    expected = len(settings["levels"]) * 15 * len(SEEDS)

    if len(subset) != expected:
        raise ValueError(
            f"{experiment}: expected {expected} results, "
            f"found {len(subset)}"
        )

    grouped = (
        subset.groupby(
            ["max_trees", "max_depth", "variant", "level"]
        )
        .agg(
            mean=(metric, "mean"),
            std=(metric, "std"),
            count=("seed", "nunique"),
        )
        .reset_index()
    )

    if not (grouped["count"] == len(SEEDS)).all():
        raise ValueError("Expected five seeds per configuration")

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.6), sharey=True
    )

    for ax, (trees, depth, size) in zip(axes, MODEL_SIZES):

        size_df = grouped[
            (grouped["max_trees"] == trees)
            & (grouped["max_depth"] == depth)
        ]

        for variant, (color, marker, linestyle) in MODEL_STYLES.items():

            values = (
                size_df[size_df["variant"] == variant]
                .sort_values("level")
            )

            if set(values["level"]) != set(settings["levels"]):
                raise ValueError(
                    f"Missing levels: {experiment}, {variant}"
                )

            x = values["level"].to_numpy()
            y = values["mean"].to_numpy()
            errors = values["std"].to_numpy()

            # The clean or control reference has zero change.
            if settings["reference_level"] not in x:
                x = np.r_[settings["reference_level"], x]
                y = np.r_[0, y]
                errors = np.r_[0, errors]

            order = np.argsort(x)

            ax.errorbar(
                x[order],
                y[order],
                yerr=errors[order],
                label=variant,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.5,
                markersize=5,
                capsize=3,
            )

        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(f"{size}\n{trees} trees, depth {depth}")
        ax.set_xlabel(settings["xlabel"])

        ticks = sorted(
            set(settings["levels"] + [settings["reference_level"]])
        )
        ax.set_xticks(ticks)

        if experiment == "distribution_shift":
            ax.set_xticklabels(["Control", "Shift"])

        if experiment == "training_subset":
            ax.invert_xaxis()

        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    title = experiment.replace("_", " ").title()
    fig.suptitle(f"Covertype: {title}", fontsize=14)

    fig.tight_layout(rect=[0, 0.17, 1, 0.94])

    for extension in ["png", "pdf"]:
        path = OUTPUT / f"{experiment}_{suffix}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("Saved:", path)

    plt.close(fig)


def main():
    df = load_results()

    for experiment in EXPERIMENTS:
        print(f"\nGenerating figures for {experiment}")

        plot_robustness(
            df,
            experiment,
            "accuracy_difference_pp",
            "Accuracy change (percentage points)",
            "accuracy",
        )

        plot_robustness(
            df,
            experiment,
            "auc_difference_pp",
            "ROC AUC change (percentage points)",
            "auc",
        )

        plot_robustness(
            df,
            experiment,
            "memory_change_pct",
            "Estimated model size change (%)",
            "memory",
        )

    print("\nAll Covertype robustness figures generated.")


if __name__ == "__main__":
    main()
