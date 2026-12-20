# AI assistance (ChatGPT):
# Assisted with visualisation of predictive performance, memory estimates
# and robustness trade-offs.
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
    / "robustness"
    / f"{DATASET}_robustness_combined.csv"
)

OUTPUT = ROOT / "figures" / DATASET / "robustness"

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


# Define experiment-specific plotting settings.
EXPERIMENTS = {
    "noise_features": {
        "levels": [4, 8, 16],
        "xlabel": "Number of irrelevant features",
        "description": "irrelevant features",
        "tradeoff_level": 16,
        "tradeoff_title": "16 irrelevant features",
        "reference_level": 0,
        "reverse_x": False,
    },
    "label_noise": {
        "levels": [10, 20],
        "xlabel": "Corrupted training labels (%)",
        "description": "label noise",
        "tradeoff_level": 20,
        "tradeoff_title": "20% label noise",
        "reference_level": 0,
        "reverse_x": False,
    },
    "training_subset": {
        "levels": [10, 25, 50],
        "xlabel": "Retained training samples (%)",
        "description": "reduced training data",
        "tradeoff_level": 10,
        "tradeoff_title": "10% training data",
        "reference_level": 100,
        "reverse_x": True,
    },
    "distribution_shift": {
        "levels": [0, 1],
        "xlabel": "Geographical scenario",
        "description": "geographical distribution shift",
        "tradeoff_level": 1,
        "tradeoff_title": "Geographical distribution shift",
        "reference_level": 0,
        "reverse_x": False,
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



def load_results(experiment):
    """Load and prepare results for the selected experiment."""

    df = pd.read_csv(INPUT)

    # Select the requested robustness experiment.
    df = df[df["experiment"] == experiment].copy()

    # Retrieve the expected levels for the experiment.
    levels = EXPERIMENTS[experiment]["levels"]

    # Calculate the expected number of evaluated models.
    expected_models = (
        len(levels)
        * len(MODEL_SIZES)
        * len(MODEL_STYLES)
        * 5
    )

    # Verify that all expected models are present.
    if len(df) != expected_models:
        raise ValueError(
            f"Expected {expected_models} models for "
            f"{experiment}, found {len(df)}"
        )

    # Verify that all expected experiment levels are present.
    if set(df["level"].unique()) != set(levels):
        raise ValueError(
            f"Unexpected levels for {experiment}"
        )

    # Assign descriptive model variant names.
    df["variant"] = df.apply(get_model_variant, axis=1)

    # Convert estimated model memory from bits to KiB.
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


def plot_relative_change(
    df,
    metric,
    ylabel,
    title,
    filename,
    levels,
    xlabel,
    reference_level=0,
    reverse_x=False,
):
    """Plot relative changes compared with the clean reference."""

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

            # Verify that all expected experiment levels are present.
            if set(values["level"]) != set(levels):
                raise ValueError(
                    f"Missing or unexpected levels for {variant}"
                )

            # Add the clean reference to the experiment levels.
            x = np.r_[reference_level, values["level"].to_numpy()]
            y = np.r_[0, values["mean"].to_numpy()]
            std = np.r_[0, values["std"].to_numpy()]

            # Sort all plotting values according to the experiment level.
            order = np.argsort(x)

            x = x[order]
            y = y[order]
            std = std[order]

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

        # Apply experiment-specific axis labels and levels.
        ax.set_xlabel(xlabel)

        # Include the clean reference in the x-axis ticks.
        ax.set_xticks(
            sorted([reference_level] + levels)
        )

        # Reverse the x-axis when decreasing levels increase difficulty.
        if reverse_x:
            ax.invert_xaxis()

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


def plot_distribution_shift_change(
    df,
    metric,
    ylabel,
    title,
    filename,
):
    """Plot relative changes compared with matched geographical controls."""

    # Verify that the correct reference type is used.
    if not (df["reference_type"] == "matched_control").all():
        raise ValueError(
            "Expected matched control references"
        )

    # Select the geographical shift results.
    subset = df[df["level"] == 1].copy()

    # Verify that all expected shift results are present.
    expected_models = (
        len(MODEL_SIZES)
        * len(MODEL_STYLES)
        * 5
    )

    if len(subset) != expected_models:
        raise ValueError(
            f"Expected {expected_models} shift models, "
            f"found {len(subset)}"
        )

    # Calculate the mean and standard deviation across seeds.
    grouped = (
        subset.groupby(
            [
                "max_trees",
                "max_depth",
                "variant",
            ]
        )
        .agg(
            mean=(metric, "mean"),
            std=(metric, "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )

    # Verify that all model configurations are present.
    expected_configurations = (
        len(MODEL_SIZES)
        * len(MODEL_STYLES)
    )

    if len(grouped) != expected_configurations:
        raise ValueError(
            f"Expected {expected_configurations} configurations"
        )

    if not (grouped["n_seeds"] == 5).all():
        raise ValueError(
            "Expected five seeds per configuration"
        )

    # Verify that all aggregated values are finite.
    if not np.isfinite(
        grouped[["mean", "std"]].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite plotting values found"
        )

    # Create the grouped bar chart.
    fig, ax = plt.subplots(figsize=(10, 5))

    # Define the positions of the model size groups.
    x = np.arange(len(MODEL_SIZES))

    # Define the width of each model variant bar.
    width = 0.15

    for i, (variant, style) in enumerate(
        MODEL_STYLES.items()
    ):

        means = []
        stds = []

        # Retrieve the aggregated values for each model size.
        for trees, depth, size in MODEL_SIZES:

            values = grouped[
                (grouped["max_trees"] == trees)
                & (grouped["max_depth"] == depth)
                & (grouped["variant"] == variant)
            ]

            if len(values) != 1:
                raise ValueError(
                    f"Missing or duplicate configuration: "
                    f"{variant}, {size}"
                )

            means.append(values["mean"].iloc[0])
            stds.append(values["std"].iloc[0])

        # Center the model variant bars around each size group.
        offset = (
            i - (len(MODEL_STYLES) - 1) / 2
        ) * width

        # Plot the mean changes with standard deviation error bars.
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            label=variant,
            color=style["color"],
            alpha=0.85,
            capsize=3,
            edgecolor=style["color"],
            linewidth=0.8,
            error_kw={
                "elinewidth": 1,
                "capthick": 1,
            },
        )

    # Add the matched control reference line.
    ax.axhline(
        0,
        color="gray",
        linewidth=0.8,
        alpha=0.8,
    )

    # Create descriptive labels for the model size groups.
    labels = [
        f"{size}\n{trees} trees, depth {depth}"
        for trees, depth, size in MODEL_SIZES
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel("Model configuration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Display horizontal grid lines behind the bars.
    ax.set_axisbelow(True)

    ax.grid(
        True,
        axis="y",
        linestyle=":",
        alpha=0.4,
    )

    # Place the shared legend below the plot.
    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0.15, 1, 1]
    )

    save_figure(fig, filename)


def plot_rmse_vs_memory(df, level, title, filename):
    """Plot the memory-performance trade-off at a selected level."""

    # Select the requested robustness level.
    subset = df[df["level"] == level]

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

    ax.set_title(title)

    ax.grid(
        True,
        which="both",
        linestyle=":",
        alpha=0.4,
    )

    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(fig, filename)




def main():
    """Generate robustness figures for all supported experiments."""

    # Generate figures for each robustness experiment.
    for experiment, settings in EXPERIMENTS.items():

        print(f"\nGenerating figures for: {experiment}")

        # Load the results for the current experiment.
        df = load_results(experiment)

        if experiment == "distribution_shift":

            # Plot RMSE changes relative to matched controls.
            plot_distribution_shift_change(
                df,
                metric="rmse_change_pct",
                ylabel="RMSE change (%)",
                title=(
                    "RMSE robustness to geographical "
                    "distribution shift"
                ),
                filename=f"{experiment}_rmse",
            )

            # Plot memory changes relative to matched controls.
            plot_distribution_shift_change(
                df,
                metric="memory_change_pct",
                ylabel="Memory change (%)",
                title=(
                    "Memory change under geographical "
                    "distribution shift"
                ),
                filename=f"{experiment}_memory",
            )

        else:

            # Plot the relative change in prediction error.
            plot_relative_change(
                df,
                metric="rmse_change_pct",
                ylabel="RMSE change (%)",
                title=(
                    f"RMSE robustness to "
                    f"{settings['description']}"
                ),
                filename=f"{experiment}_rmse",
                levels=settings["levels"],
                xlabel=settings["xlabel"],
                reference_level=settings["reference_level"],
                reverse_x=settings["reverse_x"],
            )

            # Plot the relative change in estimated model memory.
            plot_relative_change(
                df,
                metric="memory_change_pct",
                ylabel="Memory change (%)",
                title=(
                    f"Memory change under "
                    f"{settings['description']}"
                ),
                filename=f"{experiment}_memory",
                levels=settings["levels"],
                xlabel=settings["xlabel"],
                reference_level=settings["reference_level"],
                reverse_x=settings["reverse_x"],
            )

        # Plot the memory-performance trade-off at the selected level.
        plot_rmse_vs_memory(
            df,
            level=settings["tradeoff_level"],
            title=(
                "California Housing - "
                f"{settings['tradeoff_title']}"
            ),
            filename=f"{experiment}_rmse_vs_memory",
        )

    print("\nAll robustness figures generated.")


if __name__ == "__main__":
    main()
