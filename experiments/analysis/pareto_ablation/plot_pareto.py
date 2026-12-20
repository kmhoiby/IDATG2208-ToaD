# AI assistance (ChatGPT):
# Assisted with visualisation of Pareto fronts and memory-performance trade-
# offs.
# See the AI declaration in the report appendix.


"""Visualize model performance and memory Pareto fronts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

DATASETS = {
    "california_housing": {
        "metric": "rmse",
        "ylabel": "RMSE (lower is better)",
        "maximize": False,
    },
    "covtype": {
        "metric": "accuracy",
        "ylabel": "Accuracy (higher is better)",
        "maximize": True,
    },
}

MODEL_STYLES = {
    "LightGBM": {
        "color": "#333333",
        "marker": "x",
        "linestyle": "--",
    },
    "ToaD": {
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "Book baseline": {
        "color": "#009E73",
        "marker": "s",
        "linestyle": "-.",
    },
}


def load_summary(dataset):
    """Load the aggregated Pareto analysis results."""
    path = (
        RESULTS
        / dataset
        / "pareto_ablation"
        / f"{dataset}_pareto_summary.csv"
    )

    df = pd.read_csv(path)

    required = [
        "model",
        "metric",
        "metric_mean",
        "metric_ci_margin",
        "memory_kib_mean",
        "memory_kib_ci_margin",
        "pareto_family",
        "pareto_global",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("The Pareto summary is empty.")

    if set(df["model"]) != set(MODEL_STYLES):
        raise ValueError("Unexpected model families.")

    if set(df["metric"]) != {DATASETS[dataset]["metric"]}:
        raise ValueError("Unexpected performance metric.")

    return df


def get_unique_front(group):
    """Remove identical objective and uncertainty values for plotting."""
    front = group[group["pareto_family"]].copy()

    columns = [
        "memory_kib_mean",
        "metric_mean",
        "memory_kib_ci_margin",
        "metric_ci_margin",
    ]

    return (
        front.drop_duplicates(columns)
        .sort_values("memory_kib_mean")
    )


def plot_pareto(df, dataset, output_dir, zoom=False):
    """Plot model-family Pareto fronts with pointwise confidence intervals."""
    fig, ax = plt.subplots(figsize=(8, 5))

    # Show all evaluated configurations as background points.
    for model, style in MODEL_STYLES.items():
        group = df[df["model"] == model]

        ax.scatter(
            group["memory_kib_mean"],
            group["metric_mean"],
            color=style["color"],
            marker=style["marker"],
            s=15,
            alpha=0.12,
            zorder=1,
        )

    # Draw the non-dominated configurations for each model family.
    for model, style in MODEL_STYLES.items():
        group = df[df["model"] == model]
        front = get_unique_front(group)

        x = front["memory_kib_mean"].to_numpy()
        y = front["metric_mean"].to_numpy()

        xerr = front["memory_kib_ci_margin"].to_numpy()
        yerr = front["metric_ci_margin"].to_numpy()

        # A logarithmic axis requires positive memory bounds.
        if np.any(x - xerr <= 0):
            raise ValueError(
                f"Non-positive memory confidence bound for {model}"
            )

        ax.plot(
            x,
            y,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.5,
            markersize=4,
            label=model,
            zorder=3,
        )

        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=style["color"],
            elinewidth=0.7,
            capsize=2,
            alpha=0.45,
            zorder=2,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Estimated model memory (KiB)")
    ax.set_ylabel(DATASETS[dataset]["ylabel"])

    # Focus on the high-performance region of the evaluated models.
    if zoom:
        fronts = df[df["pareto_family"]]

        if DATASETS[dataset]["maximize"]:
            best = fronts["metric_mean"].max()
            worst = fronts["metric_mean"].min()
            cutoff = best - 0.25 * (best - worst)

            visible = fronts[
                fronts["metric_mean"] >= cutoff
            ]
        else:
            best = fronts["metric_mean"].min()
            worst = fronts["metric_mean"].max()
            cutoff = best + 0.25 * (worst - best)

            visible = fronts[
                fronts["metric_mean"] <= cutoff
            ]

        x_min = (
            visible["memory_kib_mean"]
            - visible["memory_kib_ci_margin"]
        ).min()

        x_max = (
            visible["memory_kib_mean"]
            + visible["memory_kib_ci_margin"]
        ).max()

        y_min = (
            visible["metric_mean"]
            - visible["metric_ci_margin"]
        ).min()

        y_max = (
            visible["metric_mean"]
            + visible["metric_ci_margin"]
        ).max()

        padding = max((y_max - y_min) * 0.05, 1e-6)

        ax.set_xlim(x_min / 1.15, x_max * 1.15)
        ax.set_ylim(y_min - padding, y_max + padding)

    ax.grid(
        True,
        which="major",
        linestyle=":",
        alpha=0.35,
    )

    ax.legend(
        title="Model family",
        frameon=True,
    )

    fig.tight_layout()

    filename = "pareto_fronts_zoom" if zoom else "pareto_fronts"

    for extension in ["png", "pdf"]:
        path = output_dir / f"{filename}.{extension}"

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

    df = load_summary(args.dataset)

    output_dir = (
        FIGURES
        / args.dataset
        / "pareto_ablation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_pareto(df, args.dataset, output_dir)
    plot_pareto(df, args.dataset, output_dir, zoom=True)


if __name__ == "__main__":
    main()
