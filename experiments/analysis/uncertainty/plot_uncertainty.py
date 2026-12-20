# AI assistance (ChatGPT):
# Assisted with visualisation of prediction interval coverage, width and
# memory trade-offs.
# See the AI declaration in the report appendix.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = "california_housing"

INPUT = (
    ROOT
    / "results"
    / DATASET
    / "uncertainty"
    / f"{DATASET}_uncertainty_combined.csv"
)

OUTPUT = ROOT / "figures" / DATASET / "uncertainty"

MODEL_SIZES = [
    (32, 2, "Small"),
    (128, 4, "Medium"),
    (256, 8, "Large"),
]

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
}

TARGET_COVERAGE = 90.0


def get_model_variant(row):
    """Return the model variant based on its penalties."""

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
    """Load and prepare the combined uncertainty results."""

    df = pd.read_csv(INPUT)

    if len(df) != 75:
        raise ValueError("Expected 75 uncertainty configurations.")

    df["variant"] = df.apply(get_model_variant, axis=1)

    # Convert probabilities to percentages.
    df["coverage_pct"] = df["coverage"] * 100

    df["quantile_crossing_pct"] = (
        df["quantile_crossing_rate"] * 100
    )

    df["bound_crossing_pct"] = (
        df["bound_crossing_rate"] * 100
    )

    # Convert estimated model memory from bits to KiB.
    df["interval_memory_kib"] = (
        df["interval_memory_bits"] / 8192
    )

    df["total_memory_kib"] = (
        df["total_memory_bits"] / 8192
    )

    # Verify that each configuration contains five seeds.
    counts = df.groupby(
        ["variant", "max_trees", "max_depth"]
    )["seed"].nunique()

    if len(counts) != 15 or not (counts == 5).all():
        raise ValueError("Incomplete model configurations.")

    return df


def summarize_results(df):
    """Calculate means and sample standard deviations."""

    metrics = [
        "coverage_pct",
        "mean_interval_width",
        "interval_memory_kib",
        "total_memory_kib",
        "quantile_crossing_pct",
        "bound_crossing_pct",
        "median_rmse",
    ]

    summary = df.groupby(
        ["variant", "max_trees", "max_depth"]
    )[metrics].agg(["mean", "std"])

    # Flatten the aggregated column names.
    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    return summary.reset_index()


def save_figure(fig, filename):
    """Save the figure in PNG and PDF formats."""

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf"]:
        path = OUTPUT / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def plot_metric_vs_model_size(
    summary,
    metric,
    ylabel,
    filename,
    target=None,
):
    """Plot a metric across the three model sizes."""

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(MODEL_SIZES))

    for variant, style in MODEL_STYLES.items():
        subset = summary[
            summary["variant"] == variant
        ].sort_values("max_trees")

        ax.errorbar(
            x,
            subset[f"{metric}_mean"],
            yerr=subset[f"{metric}_std"],
            label=variant,
            capsize=3,
            linewidth=1.5,
            markersize=6,
            **style,
        )

    if target is not None:
        ax.axhline(
            target,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"Target coverage ({target:.0f}%)",
        )

    labels = [
        f"{name}\n(Max. {tree} trees, depth {depth})"
        for tree, depth, name in MODEL_SIZES
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel("Model configuration")
    ax.set_ylabel(ylabel)

    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()

    save_figure(fig, filename)


def plot_coverage_tradeoff(
    summary,
    x_metric,
    xlabel,
    filename,
    log_scale=False,
):
    """Plot empirical coverage against memory or interval width."""

    fig, ax = plt.subplots(figsize=(8, 5))

    for variant, style in MODEL_STYLES.items():
        subset = summary[
            summary["variant"] == variant
        ].sort_values("max_trees")

        ax.errorbar(
            subset[f"{x_metric}_mean"],
            subset["coverage_pct_mean"],
            xerr=subset[f"{x_metric}_std"],
            yerr=subset["coverage_pct_std"],
            color=style["color"],
            marker=style["marker"],
            linestyle="none",
            label=variant,
            capsize=3,
            markersize=7,
        )

    ax.axhline(
        TARGET_COVERAGE,
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Target coverage (90%)",
    )

    if log_scale:
        ax.set_xscale("log")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical coverage (%)")

    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()

    save_figure(fig, filename)


def main():
    """Generate uncertainty figures across all five seeds."""

    df = load_results()
    summary = summarize_results(df)

    # Plot coverage across model sizes.
    plot_metric_vs_model_size(
        summary,
        metric="coverage_pct",
        ylabel="Empirical coverage (%)",
        filename="coverage_vs_model_size",
        target=TARGET_COVERAGE,
    )

    # Plot the coverage-memory trade-off.
    plot_coverage_tradeoff(
        summary,
        x_metric="interval_memory_kib",
        xlabel="Estimated interval memory (KiB)",
        filename="coverage_vs_memory",
        log_scale=True,
    )

    # Plot the coverage-width trade-off.
    plot_coverage_tradeoff(
        summary,
        x_metric="mean_interval_width",
        xlabel="Mean prediction interval width",
        filename="coverage_vs_interval_width",
    )

    # Plot the frequency of quantile crossing.
    plot_metric_vs_model_size(
        summary,
        metric="quantile_crossing_pct",
        ylabel="Quantile crossing rate (%)",
        filename="quantile_crossing",
    )

    print("\nAll uncertainty figures generated successfully.")


if __name__ == "__main__":
    main()
