# AI assistance (ChatGPT):
# Assisted with visualisation of relative robustness, memory trade-offs and
# early stopping.
# See the AI declaration in the report appendix.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATASET = "california_housing"

RESULTS = ROOT / "results" / DATASET / "book_baseline"

OUTPUT = ROOT / "figures" / DATASET / "book_baseline"

MODEL_STYLES = {
    "LightGBM": {
        "color": "#333333",
        "marker": "x",
        "linestyle": "--",
    },
    "ToaD (no penalties)": {
        "color": "#0072B2",
        "marker": "o",
        "linestyle": ":",
    },
    "ToaD (FP only)": {
        "color": "#009E73",
        "marker": "s",
        "linestyle": "-",
    },
    "ToaD (TP only)": {
        "color": "#E69F00",
        "marker": "^",
        "linestyle": "-.",
    },
    "ToaD (FP + TP)": {
        "color": "#CC79A7",
        "marker": "D",
        "linestyle": "--",
    },
    "Book baseline": {
        "color": "#00838F",
        "marker": "P",
        "linestyle": "-",
    },
}


def save_figure(fig, filename):
    """Save a figure in PNG and PDF formats."""

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf"]:

        path = OUTPUT / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Figure saved to: {path}")

    plt.close(fig)


def load_results():
    """Load the validated robustness comparison results."""

    summary = pd.read_csv(
        RESULTS
        / f"{DATASET}_book_baseline_robustness_comparison_summary.csv"
    )

    book = pd.read_csv(
        RESULTS
        / f"{DATASET}_book_baseline_robustness_combined.csv"
    )

    if len(summary) != 170:
        raise ValueError("Expected 170 aggregated configurations")

    if len(book) != 100:
        raise ValueError("Expected 100 book baseline configurations")

    if not (summary["n_seeds"] == 5).all():
        raise ValueError("Missing seeds in aggregated results")

    return summary, book


def add_shared_legend(fig, ax):
    """Create a shared legend for all model variants."""

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=9,
        frameon=False,
    )


def plot_relative_robustness(summary):
    """Compare relative robustness for depth-four models."""

    # Match maximum depth, but retain different tree budgets.
    data = summary.loc[
        summary["max_depth"] == 4
    ].copy()

    experiments = [
        (
            "noise_features",
            [4, 8, 16],
            "Number of noise features",
            "Irrelevant features",
        ),
        (
            "label_noise",
            [10, 20],
            "Corrupted training labels (%)",
            "Label noise",
        ),
        (
            "training_subset",
            [50, 25, 10],
            "Training data retained (%)",
            "Reduced training data",
        ),
        (
            "distribution_shift",
            [0, 1],
            "Test condition",
            "Geographical shift",
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 7.5),
    )

    for ax, experiment_info in zip(
        axes.flat,
        experiments,
    ):

        experiment, levels, xlabel, title = experiment_info

        for variant, style in MODEL_STYLES.items():

            subset = data.loc[
                (data["experiment"] == experiment)
                & (data["model_variant"] == variant)
            ].set_index("level").reindex(levels)

            if subset["mean_rmse_change_pct"].isna().any():
                raise ValueError(
                    f"Missing results: {experiment}, {variant}"
                )

            ax.errorbar(
                levels,
                subset["mean_rmse_change_pct"],
                yerr=subset["std_rmse_change_pct"],
                label=variant,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.5,
                markersize=5,
                capsize=3,
            )

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8,
            linestyle=":",
        )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Relative RMSE change (%)")
        ax.set_xticks(levels)
        ax.grid(alpha=0.2)

        if experiment == "training_subset":
            ax.invert_xaxis()

        if experiment == "distribution_shift":
            ax.set_xticklabels(["Control", "Shift"])

    fig.suptitle(
        "Relative robustness of depth-four models\n"
        "LightGBM and ToaD: 128 trees; "
        "Book baseline: up to 256 trees",
        fontsize=12,
    )

    add_shared_legend(fig, axes[0, 0])

    fig.tight_layout(
        rect=(0, 0.09, 1, 0.92)
    )

    save_figure(
        fig,
        "book_baseline_robustness_relative",
    )


def plot_memory_tradeoff(summary):
    """Compare model memory and RMSE under strong perturbations."""

    scenarios = [
        ("noise_features_16", "16 irrelevant features"),
        ("label_noise_20", "20% label noise"),
        ("training_subset_10", "10% training data"),
        ("distribution_shift_shift", "Geographical shift"),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 7.5),
    )

    for ax, (scenario, title) in zip(
        axes.flat,
        scenarios,
    ):

        for variant, style in MODEL_STYLES.items():

            subset = summary.loc[
                (summary["scenario"] == scenario)
                & (summary["model_variant"] == variant)
            ]

            expected_count = (
                2 if variant == "Book baseline" else 3
            )

            if len(subset) != expected_count:
                raise ValueError(
                    f"Missing configurations: {scenario}, {variant}"
                )

            # Plot configurations without interpolating between them.
            ax.errorbar(
                subset["mean_memory_kib"],
                subset["mean_rmse"],
                yerr=subset["std_rmse"],
                color=style["color"],
                marker=style["marker"],
                linestyle="none",
                markersize=6,
                capsize=2,
                elinewidth=0.8,
                alpha=0.85,
                label=variant,
            )

        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("Estimated model memory (KiB)")
        ax.set_ylabel("Test RMSE")
        ax.grid(
            alpha=0.2,
            which="both",
        )

    fig.suptitle(
        "Memory–performance trade-off under perturbations",
        fontsize=12,
    )

    add_shared_legend(fig, axes[0, 0])

    fig.tight_layout(
        rect=(0, 0.09, 1, 0.95)
    )

    save_figure(
        fig,
        "book_baseline_robustness_tradeoff",
    )


def plot_early_stopping(book):
    """Show the effect of training size on the selected tree count."""

    clean = pd.read_csv(
        RESULTS / f"{DATASET}_book_baseline_combined.csv"
    )

    clean = clean.loc[
        (clean["learning_rate"] == 0.1)
        & (clean["n_selected_features"] == 6)
        & (clean["max_depth"].isin([2, 4]))
    ].copy()

    if len(clean) != 10:
        raise ValueError("Expected ten clean reference models")

    clean["train_pct"] = 100

    subsets = book.loc[
        book["scenario"].str.startswith(
            "training_subset"
        )
    ].copy()

    subsets["train_pct"] = (
        subsets["scenario"]
        .str.rsplit("_", n=1)
        .str[-1]
        .astype(int)
    )

    columns = [
        "seed",
        "max_depth",
        "train_pct",
        "actual_trees",
        "early_stopping_triggered",
    ]

    data = pd.concat(
        [
            clean[columns],
            subsets[columns],
        ],
        ignore_index=True,
    )

    if len(data) != 40:
        raise ValueError("Expected 40 training size configurations")

    summary = data.groupby(
        ["max_depth", "train_pct"]
    ).agg(
        n_seeds=("seed", "nunique"),
        mean_trees=("actual_trees", "mean"),
        std_trees=("actual_trees", "std"),
        early_stopping_count=(
            "early_stopping_triggered",
            "sum",
        ),
    ).reset_index()

    if len(summary) != 8:
        raise ValueError("Expected eight aggregated configurations")

    if not (summary["n_seeds"] == 5).all():
        raise ValueError("Missing seeds in training size results")

    levels = [100, 50, 25, 10]
    positions = np.arange(len(levels))

    fig, ax = plt.subplots(
        figsize=(7.5, 4.5)
    )

    styles = {
        2: {
            "color": "#0072B2",
            "marker": "o",
        },
        4: {
            "color": "#009E73",
            "marker": "s",
        },
    }

    for depth, style in styles.items():

        subset = summary.loc[
            summary["max_depth"] == depth
        ].set_index("train_pct").reindex(levels)

        ax.errorbar(
            positions,
            subset["mean_trees"],
            yerr=subset["std_trees"],
            label=f"Depth {depth}",
            color=style["color"],
            marker=style["marker"],
            linewidth=1.5,
            capsize=4,
        )

    ax.axhline(
        256,
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Maximum tree budget",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"{level}%" for level in levels]
    )

    ax.set_xlabel("Training data retained")
    ax.set_ylabel("Number of final trees")
    ax.set_title("Selected model size versus training data")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        "book_baseline_early_stopping",
    )


def main():

    summary, book = load_results()

    plot_relative_robustness(summary)
    plot_memory_tradeoff(summary)
    plot_early_stopping(book)

    print("\nAll robustness figures generated successfully.")


if __name__ == "__main__":
    main()
