from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

D_DIR = ROOT / "results" / "robustness"
BOOK_FILE = (
    ROOT / "results" / "book_baseline" / "robustness"
    / "covertype_book_robustness.csv"
)

OUTPUT_DIR = (
    ROOT / "analysis" / "covertype" / "book_baseline"
)
FIGURE_DIR = (
    ROOT / "analysis" / "figures" / "covtype" / "book_baseline"
)

SCENARIOS = [
    "noise_features_4",
    "noise_features_8",
    "noise_features_16",
    "label_noise_10",
    "label_noise_20",
    "training_subset_10",
    "training_subset_25",
    "training_subset_50",
    "distribution_shift_control",
    "distribution_shift_shift",
]

SEEDS = [42, 43, 44, 45, 46]


def load_task_d():
    """Load the existing robustness results."""
    frames = []

    for scenario in SCENARIOS:
        for seed in SEEDS:
            path = (
                D_DIR / scenario / f"seed_{seed}"
                / "covtype" / "results.csv"
            )

            if not path.is_file():
                raise FileNotFoundError(path)

            df = pd.read_csv(path)

            required = {
                "model", "max_trees", "max_depth",
                "accuracy", "roc_auc", "memory_bits",
                "tinygbdt_penalty_feature",
                "tinygbdt_penalty_split",
                "tinygbdt_forestsize",
            }

            if not required.issubset(df.columns):
                raise ValueError(f"Missing columns in {path}")

            if "seed" in df.columns and not (df["seed"] == seed).all():
                raise ValueError(f"Incorrect seed in {path}")

            df["scenario"] = scenario
            df["seed"] = seed
            frames.append(df)

    return pd.concat(frames, ignore_index=True)


def select_task_d_models(df):
    """Use the medium-size Task D configuration."""
    df = df[
        (df["max_trees"] == 128)
        & (df["max_depth"] == 4)
    ].copy()

    # Keep the original LightGBM configuration.
    lightgbm = df[
        (df["model"] == "LightGBM")
        & (df["tinygbdt_forestsize"] == 0)
        & (df["tinygbdt_penalty_feature"] == 0)
        & (df["tinygbdt_penalty_split"] == 0)
    ].copy()

    lightgbm["variant"] = "LightGBM"

    # Keep the ToaD configuration with both penalties.
    toad = df[
        (df["model"] == "ToaD")
        & (df["tinygbdt_penalty_feature"] > 0)
        & (df["tinygbdt_penalty_split"] > 0)
        & (df["tinygbdt_forestsize"] > 0)
    ].copy()

    toad["variant"] = "ToaD (FP + TP)"

    selected = pd.concat([lightgbm, toad], ignore_index=True)

    for variant in ["LightGBM", "ToaD (FP + TP)"]:
        subset = selected[selected["variant"] == variant]

        if len(subset) != 50:
            raise ValueError(
                f"Expected 50 results for {variant}, got {len(subset)}. "
                "Check the Task D configuration before comparing."
            )

    return selected


def load_book():
    """Load the completed Book baseline evaluations."""
    df = pd.read_csv(BOOK_FILE)

    if len(df) != 100:
        raise ValueError("Expected 100 Book baseline results")

    expected = {
        "scenario", "seed", "n_selected_features",
        "accuracy", "roc_auc", "memory_bits",
    }

    if not expected.issubset(df.columns):
        raise ValueError("Missing Book baseline columns")

    df["variant"] = df["n_selected_features"].map({
        8: "Book baseline (8 features)",
        32: "Book baseline (32 features)",
    })

    if df["variant"].isna().any():
        raise ValueError("Unexpected Book baseline configuration")

    return df


def summarize(df):
    """Calculate mean and standard deviation across five seeds."""
    metrics = ["accuracy", "roc_auc", "memory_bits"]

    summary = (
        df.groupby(["scenario", "variant"])[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(column).strip("_")
        if isinstance(column, tuple) else column
        for column in summary.columns
    ]

    summary["memory_kib_mean"] = (
        summary["memory_bits_mean"] / 8192
    )

    summary["memory_kib_std"] = (
        summary["memory_bits_std"] / 8192
    )

    return summary


def plot_metric(summary, metric, ylabel, filename):
    """Plot the mean and standard deviation across scenarios."""
    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(SCENARIOS))

    variants = [
        "LightGBM",
        "ToaD (FP + TP)",
        "Book baseline (8 features)",
        "Book baseline (32 features)",
    ]

    for variant in variants:
        subset = summary[
            summary["variant"] == variant
        ].set_index("scenario").reindex(SCENARIOS)

        if subset[f"{metric}_mean"].isna().any():
            raise ValueError(f"Missing data for {variant}")

        ax.errorbar(
            x,
            subset[f"{metric}_mean"],
            yerr=subset[f"{metric}_std"],
            marker="o",
            capsize=3,
            label=variant,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS, rotation=40, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Robustness scenario")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    task_d = select_task_d_models(load_task_d())
    book = load_book()

    columns = [
        "scenario", "seed", "variant",
        "accuracy", "roc_auc", "memory_bits",
    ]

    combined = pd.concat(
        [task_d[columns], book[columns]],
        ignore_index=True,
    )

    if len(combined) != 200:
        raise ValueError(
            f"Expected 200 comparisons, got {len(combined)}"
        )

    if combined.duplicated(
        subset=["scenario", "seed", "variant"]
    ).any():
        raise ValueError("Duplicate model comparison")

    combined.to_csv(
        OUTPUT_DIR / "book_robustness_comparison.csv",
        index=False,
    )

    summary = summarize(combined)

    summary.to_csv(
        OUTPUT_DIR / "book_robustness_summary.csv",
        index=False,
    )

    plot_metric(
        summary,
        "accuracy",
        "Accuracy",
        "book_robustness_accuracy.pdf",
    )

    plot_metric(
        summary,
        "roc_auc",
        "ROC AUC",
        "book_robustness_auc.pdf",
    )

    plot_metric(
        summary,
        "memory_kib",
        "Model memory (KiB)",
        "book_robustness_memory.pdf",
    )

    print(f"Compared {len(combined)} model evaluations")
    print(f"Summary: {len(summary)} rows")
    print("Created comparison CSV, summary CSV and 3 PDF figures")
    print(f"Results: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
