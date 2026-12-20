# AI assistance (ChatGPT):
# Assisted with visualisation of structural concentration and feature
# perturbation results.
# See the AI declaration in the report appendix.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = "covtype"

RESULTS = ROOT / "results" / DATASET / "failure_diagnosis"

CONCENTRATION_INPUT = (
    RESULTS / f"{DATASET}_feature_concentration.csv"
)

PERTURBATION_INPUT = (
    RESULTS / f"{DATASET}_feature_perturbation.csv"
)

OUTPUT = ROOT / "figures" / DATASET / "failure_diagnosis"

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
    """Return a descriptive label for the model variant."""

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
    """Load and validate the failure diagnosis results."""

    concentration = pd.read_csv(CONCENTRATION_INPUT)
    perturbation = pd.read_csv(PERTURBATION_INPUT)

    if len(concentration) != 75:
        raise ValueError("Expected 75 concentration results.")

    if len(perturbation) != 450:
        raise ValueError("Expected 450 perturbation results.")

    for df in [concentration, perturbation]:

        if df.isna().any().any():
            raise ValueError("Missing result values.")

        df["model_variant"] = df.apply(
            get_model_variant, axis=1
        )

        if set(df["model_variant"]) != set(MODEL_STYLES):
            raise ValueError("Unexpected model variants.")

    # Convert threshold reuse to percentages.
    concentration["threshold_reuse_pct"] = (
        100 * concentration["threshold_reuse_rate"]
    )

    concentration_keys = [
        "model_variant",
        "max_trees",
        "max_depth",
    ]

    perturbation_keys = concentration_keys + [
        "feature_importance_group",
        "noise_level",
    ]

    # Verify five independent seeds per configuration.
    for df, keys, expected_groups in [
        (concentration, concentration_keys, 15),
        (perturbation, perturbation_keys, 90),
    ]:
        groups = df.groupby(keys)

        if len(groups) != expected_groups:
            raise ValueError("Unexpected number of groups.")

        if not (groups.size() == 5).all():
            raise ValueError("Expected five results per group.")

        if not (groups["seed"].nunique() == 5).all():
            raise ValueError("Expected five unique seeds.")

    return concentration, perturbation


def summarize_results(df, group_columns, metrics):
    """Calculate means and standard deviations across seeds."""

    summary = (
        df.groupby(group_columns)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(column).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    return summary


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

        print(f"Saved: {path}")

    plt.close(fig)


def plot_structure_metric(ax, summary, metric, ylabel):
    """Plot a structural metric across model configurations."""

    positions = np.arange(len(MODEL_SIZES))

    labels = [
        f"{name}\n({tree} trees, depth {depth})"
        for tree, depth, name in MODEL_SIZES
    ]

    for variant, style in MODEL_STYLES.items():

        means = []
        stds = []

        for tree, depth, _ in MODEL_SIZES:

            row = summary[
                (summary["model_variant"] == variant)
                & (summary["max_trees"] == tree)
                & (summary["max_depth"] == depth)
            ]

            if len(row) != 1:
                raise ValueError("Unexpected summary group.")

            means.append(
                row[f"{metric}_mean"].iloc[0]
            )

            stds.append(
                row[f"{metric}_std"].iloc[0]
            )

        ax.errorbar(
            positions,
            means,
            yerr=stds,
            label=variant,
            capsize=3,
            markersize=5,
            linewidth=1.5,
            **style,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Model configuration")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


def add_shared_legend(fig, ax):
    """Add a shared legend below the figure."""

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )


def plot_feature_concentration(summary):
    """Compare feature usage and split concentration."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5),
    )

    plot_structure_metric(
        axes[0],
        summary,
        "used_features",
        "Number of used features",
    )

    axes[0].set_title("Feature usage")
    axes[0].set_ylim(0, 55)
    axes[0].set_yticks(range(0, 55, 10))

    plot_structure_metric(
        axes[1],
        summary,
        "feature_hhi",
        "Feature concentration (HHI)",
    )

    axes[1].set_title("Split concentration")

    # The theoretical minimum for eight equally used features.
    axes[1].axhline(
        1 / 54,
        color="gray",
        linestyle=":",
        linewidth=1,
        alpha=0.7,
    )

    add_shared_legend(fig, axes[0])

    fig.tight_layout(
        rect=[0, 0.14, 1, 1]
    )

    save_figure(
        fig,
        "feature_concentration",
    )


def plot_threshold_concentration(summary):
    """Compare unique split conditions and threshold reuse."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5),
    )

    plot_structure_metric(
        axes[0],
        summary,
        "unique_feature_threshold_pairs",
        "Unique feature-threshold pairs",
    )

    axes[0].set_title("Unique split conditions")
    axes[0].set_yscale("log")

    plot_structure_metric(
        axes[1],
        summary,
        "threshold_reuse_pct",
        "Threshold reuse (%)",
    )

    axes[1].set_title("Threshold reuse")
    axes[1].set_ylim(0, 100)

    add_shared_legend(fig, axes[0])

    fig.tight_layout(
        rect=[0, 0.14, 1, 1]
    )

    save_figure(
        fig,
        "threshold_concentration",
    )


def plot_feature_perturbation(summary):
    """Compare sensitivity to high- and low-importance features."""

    fig, axes = plt.subplots(
        2, 3,
        figsize=(13, 7),
        sharex=True,
        sharey="row",
    )

    importance_groups = [
        ("high_importance", "High importance"),
        ("low_importance", "Low importance"),
    ]

    for row_index, (group, group_label) in enumerate(
        importance_groups
    ):
        for col_index, (tree, depth, name) in enumerate(
            MODEL_SIZES
        ):
            ax = axes[row_index, col_index]

            subset = summary[
                (summary["max_trees"] == tree)
                & (summary["max_depth"] == depth)
                & (summary["feature_importance_group"] == group)
            ]

            for variant, style in MODEL_STYLES.items():

                values = subset[
                    subset["model_variant"] == variant
                ].sort_values("noise_level")

                if len(values) != 3:
                    raise ValueError("Missing noise levels.")

                ax.errorbar(
                    values["noise_level"],
                    values["accuracy_change_pp_mean"],
                    yerr=values["accuracy_change_pp_std"],
                    label=variant,
                    capsize=3,
                    markersize=5,
                    linewidth=1.5,
                    **style,
                )

            # Zero indicates no change relative to clean data.
            ax.axhline(
                0,
                color="gray",
                linestyle=":",
                linewidth=1,
            )

            ax.set_xticks([0.1, 0.5, 1.0])
            ax.grid(alpha=0.25)

            ax.set_title(
                f"{name} ({tree} trees, depth {depth})"
            )

            if col_index == 0:
                ax.set_ylabel(
                    f"{group_label}\nAccuracy change (percentage points)"
                )

            if row_index == 1:
                ax.set_xlabel(
                    "Noise level (× feature std)"
                )

    add_shared_legend(fig, axes[0, 0])

    fig.tight_layout(
        rect=[0, 0.11, 1, 1]
    )

    save_figure(
        fig,
        "feature_perturbation",
    )


def main():
    """Generate all failure diagnosis figures."""

    concentration, perturbation = load_results()

    concentration_summary = summarize_results(
        concentration,
        [
            "model_variant",
            "max_trees",
            "max_depth",
        ],
        [
            "used_features",
            "feature_hhi",
            "unique_feature_threshold_pairs",
            "threshold_reuse_pct",
        ],
    )

    perturbation_summary = summarize_results(
        perturbation,
        [
            "model_variant",
            "max_trees",
            "max_depth",
            "feature_importance_group",
            "noise_level",
        ],
        [
            "accuracy_change_pp",
        ],
    )

    plot_feature_concentration(
        concentration_summary
    )

    plot_threshold_concentration(
        concentration_summary
    )

    plot_feature_perturbation(
        perturbation_summary
    )

    print("\nFailure diagnosis figures generated.")
    print("All validation checks passed.")


if __name__ == "__main__":
    main()
