
"""Calculate confidence intervals and Pareto fronts across five seeds."""

# AI assistance:
# ChatGPT assisted with the implementation and review of
# Pareto-front identification and result aggregation.
# See the report appendix for details.

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEEDS = {42, 43, 44, 45, 46}
CONFIDENCE_LEVEL = 0.95
BITS_PER_KIB = 8 * 1024

DATASETS = {
    "california_housing": {
        "metric": "rmse",
        "maximize": False,
    },
    "covtype": {
        "metric": "accuracy",
        "maximize": True,
    },
}

REPRODUCTION_KEYS = [
    "model",
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
]

BOOK_KEYS = [
    "model",
    "max_trees",
    "max_depth",
    "learning_rate",
    "n_selected_features",
    "early_stopping_round",
]


def load_results(path, metric, config_keys):
    """Load and validate individual seed results."""
    df = pd.read_csv(path)

    required = config_keys + ["seed", metric, "memory_bits"]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    if df.empty:
        raise ValueError(f"No results found in {path}")

    if df[required].isna().any().any():
        raise ValueError(f"Missing required values in {path}")

    if not np.isfinite(df[[metric, "memory_bits"]]).all().all():
        raise ValueError(f"Non-finite metric values in {path}")

    if (df["memory_bits"] <= 0).any():
        raise ValueError(f"Invalid memory values in {path}")

    if metric == "rmse" and (df[metric] < 0).any():
        raise ValueError(f"Invalid RMSE values in {path}")

    if metric == "accuracy" and not df[metric].between(0, 1).all():
        raise ValueError(f"Invalid accuracy values in {path}")

    if df.duplicated(config_keys + ["seed"]).any():
        raise ValueError(f"Duplicate configurations in {path}")

    if set(df["seed"]) != SEEDS:
        raise ValueError(f"Unexpected seeds in {path}")

    return df


def calculate_statistics(values):
    """Calculate the mean, sample standard deviation and t-interval."""
    values = np.asarray(values, dtype=float)

    n = len(values)
    mean = np.mean(values)
    std = np.std(values, ddof=1)

    alpha = 1 - CONFIDENCE_LEVEL
    critical_value = t.ppf(1 - alpha / 2, df=n - 1)

    margin = critical_value * std / np.sqrt(n)

    return {
        "mean": mean,
        "std": std,
        "ci_lower": mean - margin,
        "ci_upper": mean + margin,
        "ci_margin": margin,
    }


def aggregate_configurations(df, config_keys, metric):
    """Aggregate each configuration across the same five seeds."""
    rows = []

    for config, group in df.groupby(config_keys):
        if len(group) != len(SEEDS) or set(group["seed"]) != SEEDS:
            raise ValueError(f"Incomplete seed group: {config}")

        row = dict(zip(config_keys, config))
        row["n_seeds"] = len(group)
        row["metric"] = metric

        metric_stats = calculate_statistics(group[metric])

        memory_stats = calculate_statistics(
            group["memory_bits"] / BITS_PER_KIB
        )

        for name, value in metric_stats.items():
            row[f"metric_{name}"] = value

        for name, value in memory_stats.items():
            row[f"memory_kib_{name}"] = value

        rows.append(row)

    return pd.DataFrame(rows)


def find_pareto_front(df, maximize=False):
    """Identify non-dominated configurations using mean objectives."""
    # Determine dominance using the mean memory and performance objectives.
    # Confidence intervals describe uncertainty but are not used to determine
    # whether one configuration dominates another.
    memory = df["memory_kib_mean"].to_numpy()
    performance = df["metric_mean"].to_numpy()

    # Convert maximization into minimization.
    if maximize:
        performance = -performance

    pareto = np.ones(len(df), dtype=bool)

    for i in range(len(df)):
        no_worse = (
            (memory <= memory[i])
            & (performance <= performance[i])
        )

        strictly_better = (
            (memory < memory[i])
            | (performance < performance[i])
        )

        dominated = np.any(no_worse & strictly_better)
        pareto[i] = not dominated

    return pareto


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "dataset",
        choices=DATASETS,
        help="Dataset to analyze.",
    )

    args = parser.parse_args()

    dataset = args.dataset
    metric = DATASETS[dataset]["metric"]
    maximize = DATASETS[dataset]["maximize"]

    dataset_dir = RESULTS / dataset

    reproduction_path = (
        dataset_dir / "baseline" / f"{dataset}_combined.csv"
    )

    book_path = (
        dataset_dir
        / "book_baseline"
        / f"{dataset}_book_baseline_combined.csv"
    )

    reproduction = load_results(
        reproduction_path,
        metric,
        REPRODUCTION_KEYS,
    )

    book = load_results(
        book_path,
        metric,
        BOOK_KEYS,
    )

    if set(reproduction["model"]) != {"LightGBM", "ToaD"}:
        raise ValueError("Unexpected reproduction model families.")

    if set(book["model"]) != {"Book baseline"}:
        raise ValueError("Unexpected book baseline model family.")

    reproduction_summary = aggregate_configurations(
        reproduction,
        REPRODUCTION_KEYS,
        metric,
    )

    book_summary = aggregate_configurations(
        book,
        BOOK_KEYS,
        metric,
    )

    summary = pd.concat(
        [reproduction_summary, book_summary],
        ignore_index=True,
    )

    summary["pareto_family"] = False

    # Calculate a separate Pareto front for each model family.
    for model, group in summary.groupby("model"):
        summary.loc[group.index, "pareto_family"] = (
            find_pareto_front(group, maximize)
        )

    # Calculate the global Pareto front across all model families.
    summary["pareto_global"] = find_pareto_front(
        summary,
        maximize,
    )

    summary = summary.sort_values(
        ["model", "memory_kib_mean", "metric_mean"]
    ).reset_index(drop=True)

    front = summary[
        summary["pareto_family"] | summary["pareto_global"]
    ].copy()

    output_dir = dataset_dir / "pareto_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / f"{dataset}_pareto_summary.csv"
    front_path = output_dir / f"{dataset}_pareto_fronts.csv"

    summary.to_csv(summary_path, index=False)
    front.to_csv(front_path, index=False)

    print(f"Dataset: {dataset}")
    print(f"Performance metric: {metric}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print(f"Input rows: {len(reproduction) + len(book)}")
    print(f"Total configurations: {len(summary)}")

    print("\nConfigurations and Pareto-optimal models:")

    counts = summary.groupby("model").agg(
        configurations=("model", "size"),
        family_pareto=("pareto_family", "sum"),
        global_pareto=("pareto_global", "sum"),
    )

    print(counts.to_string())

    print("\nGlobal Pareto front:")

    columns = [
        "model",
        "max_trees",
        "max_depth",
        "metric_mean",
        "metric_ci_margin",
        "memory_kib_mean",
        "memory_kib_ci_margin",
    ]

    print(
        summary.loc[summary["pareto_global"], columns]
        .sort_values("memory_kib_mean")
        .to_string(index=False)
    )

    print(f"\nSaved configuration summary: {summary_path}")
    print(f"Saved Pareto fronts: {front_path}")


if __name__ == "__main__":
    main()
