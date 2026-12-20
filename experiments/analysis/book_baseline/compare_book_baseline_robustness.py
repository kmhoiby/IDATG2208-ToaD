# AI assistance (ChatGPT):
# Assisted with robustness comparisons and evaluation under different memory
# budgets.
# See the AI declaration in the report appendix.

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATASET = "california_housing"

RESULTS = ROOT / "results" / DATASET

ROBUSTNESS_RESULTS = RESULTS / "robustness"
BOOK_RESULTS = RESULTS / "book_baseline"

SEEDS = [42, 43, 44, 45, 46]

SCENARIOS = {
    "noise_features_4": ("noise_features", 4),
    "noise_features_8": ("noise_features", 8),
    "noise_features_16": ("noise_features", 16),
    "label_noise_10": ("label_noise", 10),
    "label_noise_20": ("label_noise", 20),
    "training_subset_10": ("training_subset", 10),
    "training_subset_25": ("training_subset", 25),
    "training_subset_50": ("training_subset", 50),
    "distribution_shift_control": ("distribution_shift", 0),
    "distribution_shift_shift": ("distribution_shift", 1),
}

MODEL_VARIANTS = [
    "LightGBM",
    "ToaD (no penalties)",
    "ToaD (FP only)",
    "ToaD (TP only)",
    "ToaD (FP + TP)",
    "Book baseline",
]

ORIGINAL_MODEL_SIZES = [
    (32, 2),
    (128, 4),
    (256, 8),
]

BOOK_MODEL_SIZES = [
    (256, 2),
    (256, 4),
]

COMMON_COLUMNS = [
    "model",
    "model_variant",
    "scenario",
    "experiment",
    "level",
    "seed",
    "max_trees",
    "max_depth",
    "actual_trees",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
    "rmse",
    "mse",
    "r2",
    "memory_bits",
    "reference_type",
    "rmse_reference",
    "r2_reference",
    "memory_bits_reference",
    "rmse_difference",
    "rmse_change_pct",
    "r2_difference",
    "memory_difference_bits",
    "memory_change_pct",
]

KEYS = [
    "scenario",
    "seed",
    "model_variant",
    "max_trees",
    "max_depth",
]


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def get_model_variant(row):
    """Identify a model variant from its penalty configuration."""

    model = row["model"]

    fp = row["tinygbdt_penalty_feature"]
    tp = row["tinygbdt_penalty_split"]
    forestsize = row["tinygbdt_forestsize"]

    if model == "LightGBM":

        require(
            fp == 0 and tp == 0 and forestsize == 0,
            "Invalid LightGBM configuration",
        )

        return "LightGBM"

    if model == "Book baseline":

        require(
            fp == 0 and tp == 0 and forestsize == 0,
            "Invalid book baseline configuration",
        )

        return "Book baseline"

    require(
        model == "ToaD",
        f"Unknown model: {model}",
    )

    require(
        forestsize == 6400000,
        "Invalid ToaD forest size",
    )

    variants = {
        (0, 0): "ToaD (no penalties)",
        (16, 0): "ToaD (FP only)",
        (0, 0.25): "ToaD (TP only)",
        (16, 0.25): "ToaD (FP + TP)",
    }

    require(
        (fp, tp) in variants,
        f"Unknown ToaD penalties: {fp}, {tp}",
    )

    return variants[(fp, tp)]


def load_original_results():
    """Load the original LightGBM and ToaD robustness results."""

    path = (
        ROBUSTNESS_RESULTS
        / f"{DATASET}_robustness_combined.csv"
    )

    df = pd.read_csv(path)

    require(
        len(df) == 750,
        "Expected 750 original robustness configurations",
    )

    require(
        df["model"].value_counts().to_dict()
        == {"ToaD": 600, "LightGBM": 150},
        "Incorrect original model counts",
    )

    df["model_variant"] = df.apply(
        get_model_variant,
        axis=1,
    )

    # Standardize the actual tree count column.
    df["actual_trees"] = df["no_trees"]

    return df[COMMON_COLUMNS].copy()


def load_book_results():
    """Load the book-based robustness results."""

    path = (
        BOOK_RESULTS
        / f"{DATASET}_book_baseline_robustness_combined.csv"
    )

    df = pd.read_csv(path)

    require(
        len(df) == 100,
        "Expected 100 book baseline configurations",
    )

    require(
        (df["model"] == "Book baseline").all(),
        "Incorrect book baseline model identifier",
    )

    require(
        (df["learning_rate"] == 0.1).all()
        and (df["n_selected_features"] == 6).all()
        and (df["max_trees"] == 256).all(),
        "Incorrect book baseline parameters",
    )

    df["model_variant"] = df.apply(
        get_model_variant,
        axis=1,
    )

    # Add the experiment and level identifiers used in Task D.
    df["experiment"] = df["scenario"].map(
        {
            scenario: experiment
            for scenario, (experiment, level)
            in SCENARIOS.items()
        }
    )

    df["level"] = df["scenario"].map(
        {
            scenario: level
            for scenario, (experiment, level)
            in SCENARIOS.items()
        }
    )

    return df[COMMON_COLUMNS].copy()


def validate_grid(df):
    """Verify that every expected configuration is present."""

    expected = set()

    for variant in MODEL_VARIANTS:

        sizes = (
            BOOK_MODEL_SIZES
            if variant == "Book baseline"
            else ORIGINAL_MODEL_SIZES
        )

        for scenario, seed, size in product(
            SCENARIOS,
            SEEDS,
            sizes,
        ):

            trees, depth = size

            expected.add(
                (scenario, seed, variant, trees, depth)
            )

    actual = set(
        df[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    require(
        not df.duplicated(KEYS).any(),
        "Duplicate comparison configurations",
    )

    require(
        actual == expected,
        "Incomplete or unexpected configuration grid",
    )

    require(
        len(df) == 850,
        "Expected exactly 850 configurations",
    )

    print("Configuration grid: PASS")


def validate_metrics(df):
    """Validate metrics and independently verify relative changes."""

    require(
        not df.isna().any().any(),
        "Missing comparison values",
    )

    numeric = df.select_dtypes(include="number")

    require(
        np.isfinite(numeric.to_numpy()).all(),
        "Non-finite comparison values",
    )

    require(
        (df["rmse"] >= 0).all()
        and (df["mse"] >= 0).all()
        and (df["r2"] <= 1).all(),
        "Invalid performance metrics",
    )

    require(
        (df["memory_bits"] > 0).all()
        and (df["memory_bits_reference"] > 0).all()
        and (df["rmse_reference"] > 0).all(),
        "Invalid reference denominators",
    )

    require(
        np.allclose(
            df["rmse"] ** 2,
            df["mse"],
            rtol=1e-10,
            atol=1e-12,
        ),
        "Inconsistent RMSE and MSE",
    )

    require(
        (df["actual_trees"] >= 1).all()
        and (df["actual_trees"] <= df["max_trees"]).all()
        and (
            df["actual_trees"]
            == np.floor(df["actual_trees"])
        ).all(),
        "Invalid actual tree counts",
    )

    # Recompute the differences from the stored reference metrics.
    expected_changes = {
        "rmse_difference": (
            df["rmse"] - df["rmse_reference"]
        ),
        "rmse_change_pct": (
            100
            * (df["rmse"] - df["rmse_reference"])
            / df["rmse_reference"]
        ),
        "r2_difference": (
            df["r2"] - df["r2_reference"]
        ),
        "memory_difference_bits": (
            df["memory_bits"]
            - df["memory_bits_reference"]
        ),
        "memory_change_pct": (
            100
            * (
                df["memory_bits"]
                - df["memory_bits_reference"]
            )
            / df["memory_bits_reference"]
        ),
    }

    for column, expected in expected_changes.items():

        require(
            np.allclose(
                df[column],
                expected,
                rtol=1e-9,
                atol=1e-9,
            ),
            f"Inconsistent relative change: {column}",
        )

    # Verify scenario identifiers and reference types.
    for scenario, (experiment, level) in SCENARIOS.items():

        subset = df.loc[
            df["scenario"] == scenario
        ]

        require(
            (subset["experiment"] == experiment).all()
            and (subset["level"] == level).all(),
            f"Incorrect scenario identifiers: {scenario}",
        )

        expected_reference = (
            "matched_control"
            if experiment == "distribution_shift"
            else "original_clean"
        )

        require(
            (
                subset["reference_type"]
                == expected_reference
            ).all(),
            f"Incorrect reference type: {scenario}",
        )

    # Verify that geographical references match the control rows.
    controls = df.loc[
        df["scenario"] == "distribution_shift_control"
    ]

    shifted = df.loc[
        df["scenario"] == "distribution_shift_shift"
    ]

    matched = shifted.merge(
        controls,
        on=[
            "seed",
            "model_variant",
            "max_trees",
            "max_depth",
        ],
        suffixes=("_shift", "_control"),
        validate="one_to_one",
    )

    require(
        len(matched) == 85,
        "Incorrect geographical pair count",
    )

    for metric in ["rmse", "r2", "memory_bits"]:

        require(
            np.allclose(
                matched[f"{metric}_reference_shift"],
                matched[f"{metric}_control"],
                rtol=1e-10,
                atol=1e-12,
            ),
            f"Incorrect geographical reference: {metric}",
        )

        require(
            np.allclose(
                controls[f"{metric}_reference"],
                controls[metric],
                rtol=1e-10,
                atol=1e-12,
            ),
            f"Incorrect control reference: {metric}",
        )

    print("Metrics and reference calculations: PASS")


def summarize_results(df):
    """Aggregate each configuration across the five seeds."""

    summary = df.groupby(
        [
            "scenario",
            "experiment",
            "level",
            "reference_type",
            "model_variant",
            "max_trees",
            "max_depth",
        ],
        sort=False,
    ).agg(
        n_seeds=("seed", "nunique"),
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_rmse_reference=("rmse_reference", "mean"),
        mean_rmse_change_pct=("rmse_change_pct", "mean"),
        std_rmse_change_pct=("rmse_change_pct", "std"),
        mean_r2=("r2", "mean"),
        std_r2=("r2", "std"),
        mean_r2_difference=("r2_difference", "mean"),
        mean_memory_bits=("memory_bits", "mean"),
        std_memory_bits=("memory_bits", "std"),
        mean_memory_change_pct=("memory_change_pct", "mean"),
        std_memory_change_pct=("memory_change_pct", "std"),
        mean_actual_trees=("actual_trees", "mean"),
        std_actual_trees=("actual_trees", "std"),
    ).reset_index()

    summary["mean_memory_kib"] = (
        summary["mean_memory_bits"] / 8192
    )

    summary["std_memory_kib"] = (
        summary["std_memory_bits"] / 8192
    )

    require(
        len(summary) == 170,
        "Expected 170 aggregated configurations",
    )

    require(
        (summary["n_seeds"] == 5).all(),
        "Missing seeds in aggregated configurations",
    )

    return summary


def compare_memory_budgets(summary):
    """Compare the lowest observed mean RMSE within memory budgets."""

    budgets = [4, 8, 16, 32, 64, 128, 256, 512]

    families = {
        "LightGBM": ["LightGBM"],
        "ToaD": MODEL_VARIANTS[1:5],
        "Book baseline": ["Book baseline"],
    }

    rows = []

    for scenario in SCENARIOS:

        scenario_data = summary.loc[
            summary["scenario"] == scenario
        ]

        for budget in budgets:

            for family, variants in families.items():

                eligible = scenario_data.loc[
                    scenario_data["model_variant"].isin(variants)
                    & (
                        scenario_data["mean_memory_kib"]
                        <= budget
                    )
                ]

                row = {
                    "scenario": scenario,
                    "memory_budget_kib": budget,
                    "model_family": family,
                    "n_eligible_configurations": len(eligible),
                    "configuration_available": not eligible.empty,
                }

                if not eligible.empty:

                    best = eligible.sort_values(
                        [
                            "mean_rmse",
                            "mean_memory_kib",
                        ]
                    ).iloc[0]

                    row.update({
                        "model_variant": best["model_variant"],
                        "max_trees": best["max_trees"],
                        "max_depth": best["max_depth"],
                        "mean_rmse": best["mean_rmse"],
                        "std_rmse": best["std_rmse"],
                        "mean_memory_kib": best["mean_memory_kib"],
                        "mean_rmse_change_pct": (
                            best["mean_rmse_change_pct"]
                        ),
                    })

                rows.append(row)

    return pd.DataFrame(rows)


def print_summary(summary, budget_results):
    """Print representative comparisons for the strongest perturbations."""

    selected_scenarios = [
        "noise_features_16",
        "label_noise_20",
        "training_subset_10",
        "distribution_shift_shift",
    ]

    columns = [
        "model_variant",
        "max_trees",
        "max_depth",
        "mean_actual_trees",
        "mean_rmse",
        "mean_rmse_change_pct",
        "std_rmse_change_pct",
        "mean_memory_kib",
        "mean_memory_change_pct",
    ]

    for scenario in selected_scenarios:

        print(f"\nScenario: {scenario}")

        subset = summary.loc[
            summary["scenario"] == scenario
        ].sort_values(
            ["model_variant", "max_depth"]
        )

        print(
            subset[columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

    print("\nMemory budget comparison:")

    for scenario in selected_scenarios:

        subset = budget_results.loc[
            (budget_results["scenario"] == scenario)
            & budget_results["memory_budget_kib"].isin(
                [16, 32, 64, 128]
            )
        ]

        table = subset.pivot(
            index="memory_budget_kib",
            columns="model_family",
            values="mean_rmse",
        )

        print(f"\nScenario: {scenario}")

        print(
            table.to_string(
                float_format=lambda value: f"{value:.4f}",
                na_rep="Unavailable",
            )
        )


def main():

    original = load_original_results()
    book = load_book_results()

    combined = pd.concat(
        [original, book],
        ignore_index=True,
    )

    validate_grid(combined)
    validate_metrics(combined)

    combined["memory_kib"] = (
        combined["memory_bits"] / 8192
    )

    combined = combined.sort_values(
        [
            "scenario",
            "model_variant",
            "max_depth",
            "seed",
        ]
    ).reset_index(drop=True)

    summary = summarize_results(combined)

    budget_results = compare_memory_budgets(summary)

    # Ensure that the output directory exists.
    BOOK_RESULTS.mkdir(parents=True, exist_ok=True)

    outputs = [
        (
            combined,
            BOOK_RESULTS
            / f"{DATASET}_book_baseline_robustness_comparison.csv"
        ),
        (
            summary,
            BOOK_RESULTS
            / f"{DATASET}_book_baseline_robustness_comparison_summary.csv"
        ),
        (
            budget_results,
            BOOK_RESULTS
            / f"{DATASET}_book_baseline_robustness_memory_budgets.csv"
        ),
    ]

    # Save the comparison files atomically.
    for df, path in outputs:

        temporary_path = path.with_suffix(".tmp")

        df.to_csv(
            temporary_path,
            index=False,
        )

        temporary_path.replace(path)

        print(f"\nResults saved to: {path}")
        print(f"Shape: {df.shape}")

    print("\nModel variant counts:")
    print(
        combined["model_variant"]
        .value_counts()
        .to_string()
    )

    print_summary(summary, budget_results)


if __name__ == "__main__":
    main()
