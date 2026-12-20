# AI assistance (ChatGPT):
# Assisted with validation and aggregation of textbook-based baseline
# results.
# See the AI declaration in the report appendix.

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results" / "book_baseline"
ANALYSIS_RESULTS = ROOT / "analysis" / "results"

DATASET = "california_housing"

SEEDS = [42, 43, 44, 45, 46]
LEARNING_RATES = [0.01, 0.05, 0.1]
DEPTHS = [2, 4]
FEATURE_COUNTS = [4, 6, 8]

MAX_TREES = 256
PATIENCE = 20

CONFIG_KEYS = [
    "learning_rate",
    "max_depth",
    "n_selected_features",
]

KEYS = ["seed"] + CONFIG_KEYS

EXPECTED_CONFIGURATIONS = set(
    product(
        LEARNING_RATES,
        DEPTHS,
        FEATURE_COUNTS,
    )
)

NUMERIC_COLUMNS = [
    "learning_rate",
    "max_depth",
    "n_selected_features",
    "retained_gain_share",
    "max_trees",
    "early_stopping_round",
    "validation_completed_iterations",
    "validation_saved_trees",
    "best_iteration",
    "validation_rmse",
    "actual_trees",
    "n_train_samples",
    "n_validation_samples",
    "n_test_samples",
    "mse",
    "rmse",
    "r2",
    "memory_bits",
]


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def validate_seed_results(df, seed):
    """Validate all configurations for one seed."""

    require(
        len(df) == len(EXPECTED_CONFIGURATIONS),
        f"Incorrect number of configurations for seed {seed}",
    )

    require(
        not df.isna().any().any(),
        f"Missing values for seed {seed}",
    )

    require(
        df["seed"].eq(seed).all(),
        f"Incorrect seed values for seed {seed}",
    )

    require(
        df["dataset"].eq(DATASET).all(),
        "Incorrect dataset",
    )

    require(
        df["model"].eq("Book baseline").all(),
        "Incorrect model type",
    )

    require(
        not df.duplicated(KEYS).any(),
        f"Duplicate configurations for seed {seed}",
    )

    actual_configurations = set(
        df[CONFIG_KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    require(
        actual_configurations == EXPECTED_CONFIGURATIONS,
        f"Incomplete parameter grid for seed {seed}",
    )

    # Verify numeric evaluation results.
    require(
        np.isfinite(
            df[NUMERIC_COLUMNS].to_numpy(dtype=float)
        ).all(),
        "Non-finite numeric values",
    )

    require(
        df["memory_bits"].gt(0).all(),
        "Invalid model memory",
    )

    require(
        df["rmse"].ge(0).all()
        and df["mse"].ge(0).all()
        and df["validation_rmse"].ge(0).all(),
        "Invalid error metrics",
    )

    require(
        np.allclose(
            df["rmse"] ** 2,
            df["mse"],
            rtol=1e-10,
            atol=1e-12,
        ),
        "RMSE and MSE do not match",
    )

    require(
        df["r2"].le(1).all(),
        "Invalid R2 values",
    )

    # Verify training and evaluation sample counts.
    require(
        df["n_train_samples"].eq(16512).all(),
        "Incorrect final training sample count",
    )

    require(
        df["n_validation_samples"].eq(3303).all(),
        "Incorrect validation sample count",
    )

    require(
        df["n_test_samples"].eq(4128).all(),
        "Incorrect test sample count",
    )

    # Verify that ToaD compression is disabled.
    for column in [
        "tinygbdt_penalty_feature",
        "tinygbdt_penalty_split",
        "tinygbdt_forestsize",
    ]:
        require(
            df[column].eq(0).all(),
            f"Unexpected ToaD parameter: {column}",
        )

    # Verify iteration limits and early stopping settings.
    require(
        df["max_trees"].eq(MAX_TREES).all(),
        "Incorrect maximum tree count",
    )

    require(
        df["early_stopping_round"].eq(PATIENCE).all(),
        "Incorrect early stopping patience",
    )

    iteration_columns = [
        "validation_completed_iterations",
        "validation_saved_trees",
        "best_iteration",
        "actual_trees",
    ]

    for column in iteration_columns:

        values = df[column].to_numpy()

        require(
            np.equal(values, np.floor(values)).all(),
            f"Non-integer iteration count: {column}",
        )

        require(
            df[column].between(1, MAX_TREES).all(),
            f"Invalid iteration count: {column}",
        )

    require(
        (
            df["best_iteration"]
            <= df["validation_saved_trees"]
        ).all(),
        "Best iteration exceeds retained validation trees",
    )

    require(
        (
            df["validation_saved_trees"]
            <= df["validation_completed_iterations"]
        ).all(),
        "Saved trees exceed completed iterations",
    )

    require(
        (
            df["actual_trees"]
            <= df["best_iteration"]
        ).all(),
        "Final tree count exceeds selected iteration",
    )

    # Verify early stopping metadata.
    require(
        pd.api.types.is_bool_dtype(
            df["early_stopping_triggered"]
        ),
        "Invalid early stopping data type",
    )

    stopped = df[df["early_stopping_triggered"]]

    require(
        (
            stopped["validation_completed_iterations"]
            - stopped["validation_saved_trees"]
        ).eq(PATIENCE).all(),
        "Incorrect early stopping tree removal",
    )

    not_stopped = df[~df["early_stopping_triggered"]]

    require(
        not_stopped["validation_completed_iterations"]
        .eq(not_stopped["validation_saved_trees"])
        .all(),
        "Unexpected validation tree removal",
    )

    # Verify feature selection metadata.
    require(
        df["retained_gain_share"]
        .between(0, 1 + 1e-12)
        .all(),
        "Invalid retained gain share",
    )

    for _, row in df.iterrows():

        names = row["selected_features"].split("|")

        require(
            len(names) == row["n_selected_features"]
            and len(set(names)) == len(names),
            "Invalid selected feature names",
        )

    for n_features, group in df.groupby(
        "n_selected_features"
    ):

        require(
            group["selected_features"].nunique() == 1,
            "Inconsistent feature selection within seed",
        )

        require(
            group["retained_gain_share"].nunique() == 1,
            "Inconsistent retained gain within seed",
        )

        if n_features == 8:
            require(
                np.allclose(
                    group["retained_gain_share"],
                    1.0,
                ),
                "All features must retain all gain",
            )

    print(f"Seed {seed}: all validation checks passed")


def load_results():
    """Load and combine results from all five seeds."""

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

        validate_seed_results(df, seed)

        frames.append(df)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    expected_rows = (
        len(SEEDS) * len(EXPECTED_CONFIGURATIONS)
    )

    require(
        len(combined) == expected_rows,
        "Incorrect combined result count",
    )

    require(
        not combined.duplicated(KEYS).any(),
        "Duplicate combined configurations",
    )

    require(
        combined.groupby(CONFIG_KEYS)["seed"]
        .nunique()
        .eq(len(SEEDS))
        .all(),
        "Missing seeds for one or more configurations",
    )

    return combined.sort_values(
        KEYS
    ).reset_index(drop=True)


def main():

    combined = load_results()

    # Create the dataset-specific book baseline output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "book_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"{DATASET}_book_baseline_combined.csv"
    )

    # Save results atomically after all checks pass.
    temporary_path = output_path.with_suffix(".tmp")

    combined.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(output_path)

    print("\nConfigurations per seed:")
    print(combined.groupby("seed").size())

    print(
        "\nEarly stopping events: "
        f"{combined['early_stopping_triggered'].sum()}"
    )

    print(
        "Best iteration below maximum: "
        f"{combined['best_iteration'].lt(MAX_TREES).sum()}"
    )

    print(
        "Reduced final tree counts: "
        f"{combined['actual_trees'].lt(combined['best_iteration']).sum()}"
    )

    print(f"\nCombined configurations: {len(combined)}")
    print(f"Combined shape: {combined.shape}")
    print(f"Results saved to: {output_path}")
    print("\nAll combined result checks passed")


if __name__ == "__main__":
    main()
