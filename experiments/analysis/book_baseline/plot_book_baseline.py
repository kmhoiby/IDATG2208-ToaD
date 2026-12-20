# AI assistance (ChatGPT):
# Assisted with visualisation of memory-performance trade-offs, shrinkage
# and feature selection.
# See the AI declaration in the report appendix.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATASET = "california_housing"

RESULTS = ROOT / "results" / DATASET / "book_baseline"

INPUT_PATH = (
    RESULTS / f"{DATASET}_book_baseline_comparison.csv"
)

OUTPUT_DIR = ROOT / "figures" / DATASET / "book_baseline"

LEARNING_RATES = [0.01, 0.05, 0.1]
FEATURE_COUNTS = [4, 6, 8]
DEPTHS = [2, 4]

MODEL_STYLES = {
    "LightGBM": {
        "color": "#333333",
        "marker": "x",
    },
    "ToaD": {
        "color": "#0072B2",
        "marker": "o",
    },
    "Book baseline": {
        "color": "#009E73",
        "marker": "D",
    },
}

FEATURE_STYLES = {
    4: {
        "color": "#0072B2",
        "marker": "o",
    },
    6: {
        "color": "#009E73",
        "marker": "s",
    },
    8: {
        "color": "#E69F00",
        "marker": "^",
    },
}

LR_STYLES = {
    0.01: {
        "color": "#0072B2",
        "marker": "o",
    },
    0.05: {
        "color": "#E69F00",
        "marker": "^",
    },
    0.1: {
        "color": "#009E73",
        "marker": "s",
    },
}


def save_figure(fig, name):
    """Save a figure in PNG and PDF formats."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf"]:

        path = OUTPUT_DIR / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Figure saved to: {path}")

    plt.close(fig)


def plot_rmse_memory(df):
    """Compare prediction error and estimated model memory."""

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Plot ToaD first to keep the other model families visible.
    plot_order = [
        "ToaD",
        "LightGBM",
        "Book baseline",
    ]

    for model in plot_order:

        group = df[df["model"] == model]
        style = MODEL_STYLES[model]

        ax.scatter(
            group["mean_memory_kib"],
            group["mean_rmse"],
            label=model,
            color=style["color"],
            marker=style["marker"],
            s=22 if model == "ToaD" else 55,
            alpha=0.35 if model == "ToaD" else 0.9,
            zorder=2 if model == "ToaD" else 3,
        )

    ax.set_xscale("log")

    ax.set_xlabel("Estimated model memory (KiB)")
    ax.set_ylabel("Mean test RMSE")

    ax.grid(
        True,
        which="major",
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        "book_baseline_rmse_memory",
    )


def plot_shrinkage(book):
    """Compare learning rates across feature counts and depths."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.5),
        sharey=True,
    )

    for ax, depth in zip(axes, DEPTHS):

        for n_features in FEATURE_COUNTS:

            group = book[
                (book["max_depth"] == depth)
                & (
                    book["n_selected_features"]
                    == n_features
                )
            ].sort_values("learning_rate")

            style = FEATURE_STYLES[n_features]

            ax.errorbar(
                group["learning_rate"],
                group["mean_rmse"],
                yerr=group["std_rmse"],
                label=f"{n_features} features",
                color=style["color"],
                marker=style["marker"],
                linestyle="-",
                capsize=3,
            )

        ax.set_title(f"Maximum depth = {depth}")
        ax.set_xlabel("Learning rate")

        ax.set_xscale("log")
        ax.set_xticks(LEARNING_RATES)
        ax.set_xticklabels(["0.01", "0.05", "0.1"])

        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Mean test RMSE")
    axes[0].legend()

    fig.tight_layout()

    save_figure(
        fig,
        "book_baseline_shrinkage",
    )


def plot_feature_selection(book):
    """Compare selected feature counts across learning rates."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.5),
        sharey=True,
    )

    for ax, depth in zip(axes, DEPTHS):

        for lr in LEARNING_RATES:

            group = book[
                (book["max_depth"] == depth)
                & np.isclose(
                    book["learning_rate"],
                    lr,
                )
            ].sort_values("n_selected_features")

            style = LR_STYLES[lr]

            ax.errorbar(
                group["n_selected_features"],
                group["mean_rmse"],
                yerr=group["std_rmse"],
                label=f"Learning rate = {lr}",
                color=style["color"],
                marker=style["marker"],
                linestyle="-",
                capsize=3,
            )

        ax.set_title(f"Maximum depth = {depth}")
        ax.set_xlabel("Number of selected features")
        ax.set_xticks(FEATURE_COUNTS)

        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Mean test RMSE")
    axes[0].legend()

    fig.tight_layout()

    save_figure(
        fig,
        "book_baseline_feature_selection",
    )


def main():

    df = pd.read_csv(INPUT_PATH)

    # Verify the expected number of configurations.
    expected_counts = {
        "LightGBM": 15,
        "ToaD": 540,
        "Book baseline": 18,
    }

    if df["model"].value_counts().to_dict() != expected_counts:
        raise ValueError("Incorrect model configuration counts")

    if not df["n_seeds"].eq(5).all():
        raise ValueError("Incorrect number of seeds")

    metrics = [
        "mean_rmse",
        "std_rmse",
        "mean_memory_kib",
    ]

    if not np.isfinite(df[metrics].to_numpy()).all():
        raise ValueError("Non-finite plotting values")

    if not df["mean_memory_kib"].gt(0).all():
        raise ValueError("Invalid model memory")

    book = df[
        df["model"] == "Book baseline"
    ].copy()

    plot_rmse_memory(df)
    plot_shrinkage(book)
    plot_feature_selection(book)

    print("\nAll book-based baseline figures created")


if __name__ == "__main__":
    main()
