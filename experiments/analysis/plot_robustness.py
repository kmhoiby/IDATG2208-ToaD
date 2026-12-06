
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "california_housing_robustness_combined.csv"
OUTPUT = ROOT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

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


def get_model_variant(row):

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

    df = pd.read_csv(INPUT)

    df = df[df["experiment"] == "noise_features"].copy()

    if len(df) != 225:
        raise ValueError(
            f"Expected 225 noise feature models, found {len(df)}"
        )

    df["variant"] = df.apply(get_model_variant, axis=1)

    df["memory_kib"] = df["memory_bits"] / (8 * 1024)

    return df


def save_figure(fig, filename):

    for extension in ["png", "pdf"]:

        path = OUTPUT / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def plot_relative_change(df, metric, ylabel, title, filename):

    grouped = (
        df.groupby(
            [
                "max_trees",
                "max_depth",
                "variant",
                "level",
            ]
        )
        .agg(
            mean=(metric, "mean"),
            std=(metric, "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )

    if not (grouped["n_seeds"] == 5).all():
        raise ValueError("Expected five seeds per configuration")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
        sharey=True,
    )

    for ax, (trees, depth, size) in zip(axes, MODEL_SIZES):

        subset = grouped[
            (grouped["max_trees"] == trees)
            & (grouped["max_depth"] == depth)
        ]

        for variant, style in MODEL_STYLES.items():

            values = subset[
                subset["variant"] == variant
            ].sort_values("level")

            if len(values) != 3:
                raise ValueError(
                    f"Missing noise levels for {variant}"
                )

            # Zero noise is the clean reference.
            x = np.r_[0, values["level"].to_numpy()]
            y = np.r_[0, values["mean"].to_numpy()]
            std = np.r_[0, values["std"].to_numpy()]

            ax.errorbar(
                x,
                y,
                yerr=std,
                label=variant,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.5,
                markersize=5,
                capsize=3,
                alpha=0.9,
                markerfacecolor=(
                    "none"
                    if variant in [
                        "ToaD (no penalties)",
                        "ToaD (FP + TP)",
                    ]
                    else style["color"]
                ),
            )

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8,
            alpha=0.6,
        )

        ax.set_title(
            f"{size}\n{trees} trees, depth {depth}"
        )

        ax.set_xlabel("Number of irrelevant features")

        ax.set_xticks([0, 4, 8, 16])

        ax.grid(
            True,
            linestyle=":",
            alpha=0.4,
        )

    axes[0].set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.suptitle(title, fontsize=14, y=0.96)

    fig.tight_layout(
        rect=[0, 0.15, 1, 0.97]
    )

    save_figure(fig, filename)


def plot_rmse_vs_memory(df):

    subset = df[df["level"] == 16]

    grouped = (
        subset.groupby(
            [
                "max_trees",
                "max_depth",
                "variant",
            ]
        )
        .agg(
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_memory=("memory_kib", "mean"),
            std_memory=("memory_kib", "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )

    if len(grouped) != 15:
        raise ValueError("Expected 15 model configurations")

    if not (grouped["n_seeds"] == 5).all():
        raise ValueError("Expected five seeds per configuration")

    fig, ax = plt.subplots(figsize=(8, 5))

    for variant, style in MODEL_STYLES.items():

        values = grouped[
            grouped["variant"] == variant
        ].sort_values("max_trees")

        ax.errorbar(
            values["mean_memory"],
            values["mean_rmse"],
            xerr=values["std_memory"],
            yerr=values["std_rmse"],
            label=variant,
            color=style["color"],
            marker=style["marker"],
            linestyle="none",
            markersize=7,
            capsize=3,
            alpha=0.9,
            markerfacecolor=(
                "none"
                if variant in [
                    "ToaD (no penalties)",
                    "ToaD (FP + TP)",
                ]
                else style["color"]
            ),
        )

    ax.set_xscale("log")

    ax.set_xlabel("Estimated model memory (KiB)")
    ax.set_ylabel("Test RMSE")

    ax.set_title(
        "California Housing - 16 irrelevant features"
    )

    ax.grid(
        True,
        which="both",
        linestyle=":",
        alpha=0.4,
    )

    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        "noise_features_rmse_vs_memory",
    )


def main():

    df = load_results()

    plot_relative_change(
        df,
        metric="rmse_change_pct",
        ylabel="RMSE change (%)",
        title="California Housing - Robustness to irrelevant features",
        filename="noise_features_rmse",
    )

    plot_relative_change(
        df,
        metric="memory_change_pct",
        ylabel="Estimated model memory change (%)",
        title="California Housing - Memory robustness",
        filename="noise_features_memory",
    )

    plot_rmse_vs_memory(df)

    print("\nAll robustness figures generated.")


if __name__ == "__main__":
    main()
