# AI assistance (ChatGPT):
# Assisted with matched penalty comparisons, interaction effects and
# aggregation across seeds.
# See the AI declaration in the report appendix.


"""Analyze matched feature and threshold penalty ablations."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from analyze_pareto import (
    RESULTS,
    DATASETS,
    SEEDS,
    BITS_PER_KIB,
    REPRODUCTION_KEYS,
    load_results,
    calculate_statistics,
)


TREES = [16, 32, 64, 128, 256]
DEPTHS = [2, 4, 8]

FP_COLUMN = "tinygbdt_penalty_feature"
TP_COLUMN = "tinygbdt_penalty_split"

MATCH_KEYS = ["seed", "max_trees", "max_depth"]

VARIANTS = {
    "LightGBM": ("LightGBM", 0, 0),
    "ToaD (no penalties)": ("ToaD", 0, 0),
    "ToaD (FP only)": ("ToaD", 16, 0),
    "ToaD (TP only)": ("ToaD", 0, 0.25),
    "ToaD (FP + TP)": ("ToaD", 16, 0.25),
}

COMPARISONS = {
    "Compact representation": (
        "ToaD (no penalties)",
        "LightGBM",
    ),
    "FP only": (
        "ToaD (FP only)",
        "ToaD (no penalties)",
    ),
    "TP only": (
        "ToaD (TP only)",
        "ToaD (no penalties)",
    ),
    "FP + TP": (
        "ToaD (FP + TP)",
        "ToaD (no penalties)",
    ),
    "Full ToaD": (
        "ToaD (FP + TP)",
        "LightGBM",
    ),
}


def select_variants(df):
    """Select and validate the matched ablation configurations."""
    expected_keys = set(
        product(sorted(SEEDS), TREES, DEPTHS)
    )

    selected = []

    for name, (model, fp, tp) in VARIANTS.items():
        mask = (
            (df["model"] == model)
            & (df[FP_COLUMN] == fp)
            & (df[TP_COLUMN] == tp)
        )

        group = df.loc[mask].copy()

        if group.duplicated(MATCH_KEYS).any():
            raise ValueError(
                f"Duplicate configurations for {name}"
            )

        actual_keys = set(
            group[MATCH_KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        if actual_keys != expected_keys:
            raise ValueError(
                f"Incomplete configurations for {name}"
            )

        group["variant"] = name
        group["memory_kib"] = (
            group["memory_bits"] / BITS_PER_KIB
        )

        selected.append(group)

    return pd.concat(selected, ignore_index=True)


def calculate_comparisons(df, metric, maximize):
    """Calculate paired differences against matched references."""
    results = []

    for name, (variant, reference) in COMPARISONS.items():
        target = df[df["variant"] == variant]
        control = df[df["variant"] == reference]

        columns = MATCH_KEYS + [metric, "memory_bits"]

        paired = target[columns].merge(
            control[columns],
            on=MATCH_KEYS,
            suffixes=("_target", "_reference"),
            validate="one_to_one",
        )

        if len(paired) != len(SEEDS) * len(TREES) * len(DEPTHS):
            raise ValueError(
                f"Incomplete paired comparison: {name}"
            )

        paired["comparison"] = name
        paired["variant"] = variant
        paired["reference"] = reference

        # Positive values represent worse predictive performance.
        difference = (
            paired[f"{metric}_target"]
            - paired[f"{metric}_reference"]
        )

        paired["performance_change"] = (
            -difference if maximize else difference
        )

        # Positive values represent memory savings.
        paired["memory_reduction_pct"] = 100 * (
            1
            - paired["memory_bits_target"]
            / paired["memory_bits_reference"]
        )

        paired["memory_difference_kib"] = (
            paired["memory_bits_target"]
            - paired["memory_bits_reference"]
        ) / BITS_PER_KIB

        results.append(paired)

    return pd.concat(results, ignore_index=True)


def calculate_interactions(df, metric, maximize):
    """Calculate the factorial interaction between both penalties."""
    # The factorial interaction measures whether the combined effect
    # differs from the sum of the individual penalty effects.
    # A value near zero indicates approximately additive effects.
    toad = df[df["model"] == "ToaD"]

    performance = toad.pivot(
        index=MATCH_KEYS,
        columns="variant",
        values=metric,
    )

    memory = toad.pivot(
        index=MATCH_KEYS,
        columns="variant",
        values="memory_kib",
    )

    def interaction(table):
        return (
            table["ToaD (FP + TP)"]
            - table["ToaD (FP only)"]
            - table["ToaD (TP only)"]
            + table["ToaD (no penalties)"]
        )

    performance_interaction = interaction(performance)

    if maximize:
        performance_interaction = -performance_interaction

    result = pd.DataFrame({
        "performance_interaction": performance_interaction,
        "memory_interaction_kib": interaction(memory),
    })

    return result.reset_index()


def summarize_by_seed(df, group_keys, value_columns):
    """Average configurations within seeds before estimating uncertainty."""
    # Treat seeds as the units of replication rather than individual
    # tree-depth configurations, which share the same dataset split.
    seed_means = (
        df.groupby(group_keys + ["seed"])[value_columns]
        .mean()
        .reset_index()
    )

    rows = []

    if group_keys:
        groups = seed_means.groupby(group_keys)
    else:
        groups = [((), seed_means)]

    for config, group in groups:
        if set(group["seed"]) != SEEDS:
            raise ValueError(
                f"Incomplete seed group: {config}"
            )

        if not isinstance(config, tuple):
            config = (config,)

        row = dict(zip(group_keys, config))
        row["n_seeds"] = len(group)

        for column in value_columns:
            stats = calculate_statistics(group[column])

            for name, value in stats.items():
                row[f"{column}_{name}"] = value

        rows.append(row)

    return pd.DataFrame(rows)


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

    source_path = (
        dataset_dir / "baseline" / f"{dataset}_combined.csv"
    )

    df = load_results(
        source_path,
        metric,
        REPRODUCTION_KEYS,
    )

    ablation = select_variants(df)

    comparisons = calculate_comparisons(
        ablation,
        metric,
        maximize,
    )

    interactions = calculate_interactions(
        ablation,
        metric,
        maximize,
    )

    # Summarize absolute performance and memory.
    variant_summary = summarize_by_seed(
        ablation,
        ["variant"],
        [metric, "memory_kib"],
    )

    # Summarize paired effects across all configurations.
    effect_columns = [
        "performance_change",
        "memory_reduction_pct",
        "memory_difference_kib",
    ]

    comparison_summary = summarize_by_seed(
        comparisons,
        ["comparison"],
        effect_columns,
    )

    # Preserve configuration-specific effects for detailed analysis.
    configuration_summary = summarize_by_seed(
        comparisons,
        ["comparison", "max_trees", "max_depth"],
        effect_columns,
    )

    interaction_summary = summarize_by_seed(
        interactions,
        [],
        [
            "performance_interaction",
            "memory_interaction_kib",
        ],
    )

    output_dir = dataset_dir / "pareto_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "ablation_models": ablation,
        "ablation_pairs": comparisons,
        "ablation_variant_summary": variant_summary,
        "ablation_effects": comparison_summary,
        "ablation_configuration_effects": configuration_summary,
        "ablation_interactions": interactions,
        "ablation_interaction_summary": interaction_summary,
    }

    print(f"Dataset: {dataset}")
    print(f"Performance metric: {metric}")
    print(f"Ablation models: {len(ablation)}")
    print(f"Paired comparisons: {len(comparisons)}")
    print(f"Factorial interactions: {len(interactions)}")

    print("\nAbsolute variant statistics:")

    print(
        variant_summary[
            [
                "variant",
                f"{metric}_mean",
                f"{metric}_ci_margin",
                "memory_kib_mean",
                "memory_kib_ci_margin",
            ]
        ].to_string(index=False)
    )

    print("\nPaired ablation effects:")

    print(
        comparison_summary[
            [
                "comparison",
                "performance_change_mean",
                "performance_change_ci_margin",
                "memory_reduction_pct_mean",
                "memory_reduction_pct_ci_margin",
            ]
        ].to_string(index=False)
    )

    print("\nFactorial interaction statistics:")
    print(interaction_summary.to_string(index=False))

    for name, table in outputs.items():
        path = output_dir / f"{dataset}_{name}.csv"

        table.to_csv(path, index=False)

        print(f"\nSaved {len(table)} rows: {path}")


if __name__ == "__main__":
    main()
