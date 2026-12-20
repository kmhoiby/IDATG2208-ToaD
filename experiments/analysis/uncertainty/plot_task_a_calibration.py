# AI assistance (ChatGPT):
# Assisted with aggregation and visualisation of calibration results across
# seeds.
# See the AI declaration in the report appendix.


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


# Project directories.
ROOT = Path(__file__).resolve().parents[2]

RESULTS = (
    ROOT / "analysis" / "results" / "covtype"
    / "calibration_task_a" / "covtype_calibrated_comparison.csv"
)

OUTPUT = (
    ROOT / "analysis" / "figures" / "covtype"
    / "calibration_task_a"
)

SEEDS = [42, 43, 44, 45, 46]
VARIANTS = ["LightGBM", "ToaD"]
STAGES = ["Before calibration", "After calibration"]


def calculate_ci(values):
    """Calculate the mean and 95% Student's t confidence interval."""

    values = np.asarray(values, dtype=float)
    n = len(values)

    mean = np.mean(values)
    standard_error = np.std(values, ddof=1) / np.sqrt(n)
    margin = t.ppf(0.975, df=n - 1) * standard_error

    return mean, margin


def plot_metric(df, metric, ylabel, filename):
    """Plot calibration results with 95% confidence intervals."""

    fig, ax = plt.subplots(figsize=(7, 4.5))

    x = np.arange(len(VARIANTS))
    offsets = [-0.14, 0.14]

    for index, stage in enumerate(STAGES):
        means = []
        margins = []

        for variant in VARIANTS:
            values = (
                df[
                    (df["variant"] == variant)
                    & (df["calibration"] == stage)
                ]
                .sort_values("seed")[metric]
                .to_numpy()
            )

            mean, margin = calculate_ci(values)
            means.append(mean)
            margins.append(margin)

        ax.errorbar(
            x + offsets[index],
            means,
            yerr=margins,
            fmt="o",
            capsize=5,
            markersize=7,
            label=stage,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(VARIANTS)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} before and after calibration")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(OUTPUT / f"{filename}.png", dpi=300)
    fig.savefig(OUTPUT / f"{filename}.pdf")

    plt.close(fig)


def main():
    """Generate calibration comparison figures."""

    df = pd.read_csv(RESULTS)

    if len(df) != 20:
        raise ValueError("Expected 20 calibration results.")

    for variant in VARIANTS:
        for stage in STAGES:
            subset = df[
                (df["variant"] == variant)
                & (df["calibration"] == stage)
            ]

            if sorted(subset["seed"].tolist()) != SEEDS:
                raise ValueError(
                    f"Missing or duplicate seeds: {variant}, {stage}"
                )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    plot_metric(
        df,
        metric="brier_score",
        ylabel="Brier score",
        filename="calibration_brier",
    )

    plot_metric(
        df,
        metric="ece",
        ylabel="Expected Calibration Error (ECE)",
        filename="calibration_ece",
    )

    print("Calibration figures created successfully.")
    print("Figures saved to:", OUTPUT)


if __name__ == "__main__":
    main()
