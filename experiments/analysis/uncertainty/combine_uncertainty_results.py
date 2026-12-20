# AI assistance (ChatGPT):
# Assisted with validation and aggregation of quantile regression results
# across seeds.
# See the AI declaration in the report appendix.

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "uncertainty"
ANALYSIS_RESULTS = ROOT / "analysis" / "results"

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]

MODEL_SIZES = [
    (32, 2),
    (128, 4),
    (256, 8),
]

MODEL_VARIANTS = [
    ("LightGBM", 0, 0, 0),
    ("ToaD", 0, 0, 6400000),
    ("ToaD", 16, 0, 6400000),
    ("ToaD", 0, 0.25, 6400000),
    ("ToaD", 16, 0.25, 6400000),
]

QUANTILES = ["q05", "q50", "q95"]

KEYS = [
    "model",
    "seed",
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
]

PROBABILITY_COLUMNS = [
    "target_coverage",
    "coverage",
    "coverage_error",
    "lower_tail",
    "upper_tail",
    "bound_crossing_rate",
    "quantile_crossing_rate",
]


def expected_configurations(seed):
    """Return the expected model configurations for one seed."""

    return {
        (model, seed, tree, depth, fp, tp, ms)
        for tree, depth in MODEL_SIZES
        for model, fp, tp, ms in MODEL_VARIANTS
    }


def validate_results(df, seed, path):
    """Validate the uncertainty results for one seed."""

    expected = expected_configurations(seed)

    # Validate the number of configurations.
    if len(df) != len(expected):
        raise ValueError(f"Unexpected row count: {path}")

    if df.duplicated(subset=KEYS).any():
        raise ValueError(f"Duplicate configurations: {path}")

    actual = set(
        df[KEYS].itertuples(index=False, name=None)
    )

    if actual != expected:
        raise ValueError(f"Unexpected configurations: {path}")

    # Validate numeric values.
    numeric = df.select_dtypes(include=[np.number])

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"Non-finite values: {path}")

    if not (df["n_test"] == 4128).all():
        raise ValueError(f"Unexpected test set size: {path}")

    # Validate probability-based metrics.
    for column in PROBABILITY_COLUMNS:
        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Invalid probability in {column}: {path}"
            )

    if not np.allclose(df["target_coverage"], 0.90):
        raise ValueError(f"Incorrect target coverage: {path}")

    expected_error = abs(
        df["coverage"] - df["target_coverage"]
    )

    if not np.allclose(
        df["coverage_error"], expected_error
    ):
        raise ValueError(f"Incorrect coverage error: {path}")

    # Bound crossings must be included in all quantile crossings.
    if (
        df["bound_crossing_rate"]
        > df["quantile_crossing_rate"]
    ).any():
        raise ValueError(f"Invalid crossing rates: {path}")

    # Validate coverage decomposition for non-crossing bounds.
    valid = df["bound_crossing_rate"] == 0

    probability_sum = (
        df.loc[valid, "coverage"]
        + df.loc[valid, "lower_tail"]
        + df.loc[valid, "upper_tail"]
    )

    if not np.allclose(probability_sum, 1.0):
        raise ValueError(
            f"Invalid coverage decomposition: {path}"
        )

    # Validate interval widths and prediction errors.
    nonnegative_columns = [
        "mean_interval_width",
        "median_interval_width",
        "median_rmse",
        "median_mae",
    ]

    for column in nonnegative_columns:
        if (df[column] < 0).any():
            raise ValueError(
                f"Negative metric in {column}: {path}"
            )

    # Validate individual quantile models.
    for suffix in QUANTILES:
        if (df[f"pinball_loss_{suffix}"] < 0).any():
            raise ValueError(f"Negative pinball loss: {path}")

        if (df[f"memory_bits_{suffix}"] <= 0).any():
            raise ValueError(f"Invalid model memory: {path}")

        trees = df[f"actual_trees_{suffix}"]

        if (
            (trees <= 0)
            | (trees > df["max_trees"])
            | (trees != np.floor(trees))
        ).any():
            raise ValueError(f"Invalid tree count: {path}")

    # Independently verify the combined memory estimates.
    interval_memory = (
        df["memory_bits_q05"]
        + df["memory_bits_q95"]
    )

    total_memory = (
        interval_memory + df["memory_bits_q50"]
    )

    if not (
        df["interval_memory_bits"] == interval_memory
    ).all():
        raise ValueError(f"Incorrect interval memory: {path}")

    if not (
        df["total_memory_bits"] == total_memory
    ).all():
        raise ValueError(f"Incorrect total memory: {path}")


def main():
    """Combine and validate uncertainty results across all seeds."""

    frames = []

    for seed in SEEDS:
        path = (
            RESULTS
            / f"seed_{seed}"
            / DATASET
            / "results.csv"
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        validate_results(df, seed, path)

        frames.append(df)

        print(
            f"Seed {seed}: "
            f"{len(df)} configurations validated."
        )

    # Combine all validated result files.
    combined = pd.concat(frames, ignore_index=True)

    expected_rows = (
        len(SEEDS)
        * len(MODEL_SIZES)
        * len(MODEL_VARIANTS)
    )

    if len(combined) != expected_rows:
        raise ValueError("Unexpected combined row count.")

    if combined.duplicated(subset=KEYS).any():
        raise ValueError("Duplicate combined configurations.")

    # Verify that each configuration contains all five seeds.
    configuration_keys = [
        key for key in KEYS if key != "seed"
    ]

    seed_counts = combined.groupby(
        configuration_keys
    )["seed"].nunique()

    if not (seed_counts == len(SEEDS)).all():
        raise ValueError("Incomplete seed coverage.")

    # Report models that contain fewer trees than requested.
    incomplete_tree_counts = []

    for suffix in QUANTILES:
        mask = (
            combined[f"actual_trees_{suffix}"]
            < combined["max_trees"]
        )

        subset = combined.loc[
            mask,
            KEYS + [f"actual_trees_{suffix}"],
        ].copy()

        subset["quantile"] = suffix

        subset = subset.rename(
            columns={
                f"actual_trees_{suffix}": "actual_trees"
            }
        )

        incomplete_tree_counts.append(subset)

    reduced_trees = pd.concat(
        incomplete_tree_counts,
        ignore_index=True,
    )

    print("\nModels with fewer trees than requested:")
    print(f"Count: {len(reduced_trees)}")

    if not reduced_trees.empty:
        print(reduced_trees.to_string(index=False))

    # Create the dataset-specific uncertainty output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "uncertainty"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"{DATASET}_uncertainty_combined.csv"
    )

    temporary_path = output_path.with_suffix(".tmp")

    combined.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)

    print("\nCombined results:")
    print(f"Rows: {len(combined)}")
    print(f"Columns: {len(combined.columns)}")
    print(f"Seeds: {sorted(combined['seed'].unique())}")

    print("\nConfigurations per model:")
    print(combined["model"].value_counts().to_string())

    print(f"\nSaved results to:\n{output_path}")
    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
