# AI assistance (ChatGPT):
# Assisted with visualisation of matched feature and threshold penalty
# ablation effects.
# See the AI declaration in the report appendix.


"""Visualize matched ablation effects with confidence intervals."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_pareto import RESULTS, DATASETS
from plot_pareto import FIGURES


COMPARISON_STYLES = {
    "Compact representation": "#0072B2",
    "FP only": "#009E73",
    "TP only": "#E69F00",
    "FP + TP": "#CC79A7",
    "Full ToaD": "#0072B2",
}

COMPARISON_LABELS = {
    "Compact representation": "Compact repr.",
    "FP only": "FP only",
    "TP only": "TP only",
    "FP + TP": "FP + TP",
    "Full ToaD": "Full ToaD",
}


def load_effects(dataset):
    """Load and validate the aggregated ablation effects."""
    path = (
        RESULTS
        / dataset
        / "pareto_ablation"
        / f"{dataset}_ablation_effects.csv"
    )

    df = pd.read_csv(path)

    required = [
        "comparison",
        "n_seeds",
        "performance_change_mean",
        "performance_change_ci_margin",
        "memory_reduction_pct_mean",
        "memory_reduction_pct_ci_margin",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df["comparison"].duplicated().any():
        raise ValueError("Duplicate ablation comparisons.")

    if set(df["comparison"]) != set(COMPARISON_STYLES):
        raise ValueError("Unexpected ablation comparisons.")

    if not (df["n_seeds"] == 5).all():
        raise ValueError("Unexpected number of seeds.")

    if not np.isfinite(df[required[1:]]).all().all():
        raise ValueError("Invalid ablation statistics.")

    return df.set_index("comparison")


def plot_effects(ax, df, comparisons, metric, xlabel, title):
    """Draw paired mean effects and their confidence intervals."""
    positions = np.arange(len(comparisons))

    for position, comparison in zip(positions, comparisons):
        row = df.loc[comparison]

        ax.errorbar(
            row[f"{metric}_mean"],
            position,
            xerr=row[f"{metric}_ci_margin"],
            fmt="o",
            color=COMPARISON_STYLES[comparison],
            markersize=6,
            elinewidth=1.5,
            capsize=4,
            zorder=3,
        )

    # Zero represents no difference from the reference model.
    ax.axvline(
        0,
        color="#666666",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(
        [COMPARISON_LABELS[name] for name in comparisons]
    )

    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11)

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.35,
    )


def plot_ablation(df, dataset, output_dir):
    """Create a three-panel ablation figure."""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4),
        gridspec_kw={"width_ratios": [1, 1, 1.4]},
    )

    # Compare compact representation and full ToaD against LightGBM.
    plot_effects(
        axes[0],
        df,
        ["Compact representation", "Full ToaD"],
        "memory_reduction_pct",
        "Memory reduction (%)",
        "(a) Relative to LightGBM",
    )

    # Isolate the additional memory savings from the penalties.
    plot_effects(
        axes[1],
        df,
        ["FP only", "TP only", "FP + TP"],
        "memory_reduction_pct",
        "Memory reduction (%)",
        "(b) Relative to unpenalized ToaD",
    )

    # Show predictive performance changes for all comparisons.
    metric = DATASETS[dataset]["metric"]

    if metric == "accuracy":
        performance_label = "Accuracy loss (lower is better)"
    else:
        performance_label = "RMSE change (lower is better)"

    plot_effects(
        axes[2],
        df,
        [
            "Compact representation",
            "FP only",
            "TP only",
            "FP + TP",
            "Full ToaD",
        ],
        "performance_change",
        performance_label,
        "(c) Predictive performance",
    )

    # Keep zero visible in both memory reduction panels.
    for ax in axes[:2]:
        lower, upper = ax.get_xlim()
        ax.set_xlim(min(lower, 0), upper)

    axes[2].ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(-3, 3),
        useMathText=True,
    )

    fig.tight_layout()

    for extension in ["png", "pdf"]:
        path = output_dir / f"penalty_ablation.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved figure: {path}")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "dataset",
        choices=DATASETS,
        help="Dataset to visualize.",
    )

    args = parser.parse_args()

    df = load_effects(args.dataset)

    output_dir = (
        FIGURES
        / args.dataset
        / "pareto_ablation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_ablation(df, args.dataset, output_dir)


if __name__ == "__main__":
    main()
