# AI assistance (ChatGPT):
# Assisted with validation, aggregation and comparison against matched
# reference configurations.
# See the AI declaration in the report appendix.

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results" / "book_baseline" / "robustness"
ANALYSIS_RESULTS = ROOT / "analysis" / "results"

DATASET = "california_housing"

SEEDS = [42, 43, 44, 45, 46]
DEPTHS = [2, 4]

LEARNING_RATE = 0.1
N_FEATURES = 6
MAX_TREES = 256
PATIENCE = 20

SCENARIOS = {
    "noise_features_4": (12, 16512),
    "noise_features_8": (16, 16512),
    "noise_features_16": (24, 16512),
    "label_noise_10": (8, 16512),
    "label_noise_20": (8, 16512),
    "training_subset_10": (8, 1651),
    "training_subset_25": (8, 4128),
    "training_subset_50": (8, 8256),
    "distribution_shift_control": (8, 7000),
    "distribution_shift_shift": (8, 7000),
}

SHIFT_TEST_COUNTS = {
    42: 2398,
    43: 2411,
    44: 2349,
    45: 2335,
    46: 2330,
}

KEYS = [
    "seed",
    "learning_rate",
    "max_depth",
    "n_selected_features",
]

METRICS = [
    "rmse",
    "mse",
    "r2",
    "memory_bits",
]

REFERENCE_COLUMNS = METRICS + [
    "best_iteration",
    "actual_trees",
    "validation_rmse",
    "selected_features",
]


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def validate_results(df, scenario, seed):
    """Validate one scenario and seed result file."""

    context = f"{scenario}, seed {seed}"

    n_input_features, n_train = SCENARIOS[scenario]

    n_valid = int(np.ceil(n_train * 0.2))
    n_inner_train = n_train - n_valid

    n_test = (
        SHIFT_TEST_COUNTS[seed]
        if scenario.startswith("distribution_shift")
        else 4128
    )

    require(
        len(df) == 2,
        f"Expected two configurations: {context}",
    )

    require(
        not df.isna().any().any(),
        f"Missing result values: {context}",
    )

    require(
        set(df["max_depth"]) == set(DEPTHS),
        f"Incorrect depth configurations: {context}",
    )

    require(
        not df.duplicated(KEYS).any(),
        f"Duplicate configurations: {context}",
    )

    # Validate fixed model parameters and dataset identifiers.
    expected_values = {
        "dataset": DATASET,
        "model": "Book baseline",
        "scenario": scenario,
        "seed": seed,
        "learning_rate": LEARNING_RATE,
        "n_selected_features": N_FEATURES,
        "max_trees": MAX_TREES,
        "early_stopping_round": PATIENCE,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
        "n_input_features": n_input_features,
        "n_train_samples": n_train,
        "n_inner_train_samples": n_inner_train,
        "n_validation_samples": n_valid,
        "n_test_samples": n_test,
    }

    for column, expected in expected_values.items():

        require(
            (df[column] == expected).all(),
            f"Incorrect {column}: {context}",
        )

    # Validate evaluation metrics.
    numeric_columns = METRICS + [
        "validation_rmse",
        "retained_gain_share",
    ]

    require(
        np.isfinite(
            df[numeric_columns].to_numpy(dtype=float)
        ).all(),
        f"Non-finite metrics: {context}",
    )

    require(
        (df["memory_bits"] > 0).all(),
        f"Invalid model memory: {context}",
    )

    require(
        (df["rmse"] >= 0).all()
        and (df["mse"] >= 0).all()
        and (df["validation_rmse"] >= 0).all(),
        f"Invalid error metrics: {context}",
    )

    require(
        np.allclose(
            df["rmse"] ** 2,
            df["mse"],
            rtol=1e-10,
            atol=1e-12,
        ),
        f"Inconsistent RMSE and MSE: {context}",
    )

    require(
        (df["r2"] <= 1).all(),
        f"Invalid R2: {context}",
    )

    # Validate iteration counts.
    iteration_columns = [
        "validation_completed_iterations",
        "validation_saved_trees",
        "best_iteration",
        "actual_trees",
    ]

    for column in iteration_columns:

        values = df[column].to_numpy(dtype=float)

        require(
            np.isfinite(values).all()
            and np.all(values == np.floor(values))
            and np.all(values >= 1)
            and np.all(values <= MAX_TREES),
            f"Invalid {column}: {context}",
        )

    require(
        (
            df["actual_trees"]
            <= df["best_iteration"]
        ).all(),
        f"Invalid final tree count: {context}",
    )

    require(
        (
            df["best_iteration"]
            <= df["validation_saved_trees"]
        ).all(),
        f"Invalid best iteration: {context}",
    )

    require(
        (
            df["validation_saved_trees"]
            <= df["validation_completed_iterations"]
        ).all(),
        f"Invalid saved tree count: {context}",
    )

    # Validate early stopping behavior.
    require(
        pd.api.types.is_bool_dtype(
            df["early_stopping_triggered"]
        ),
        f"Invalid early stopping indicator: {context}",
    )

    stopped = df["early_stopping_triggered"]

    require(
        (
            df.loc[stopped, "validation_completed_iterations"]
            - df.loc[stopped, "validation_saved_trees"]
            == PATIENCE
        ).all(),
        f"Inconsistent early stopping: {context}",
    )

    # Validate feature selection metadata.
    require(
        df["retained_gain_share"].between(0, 1).all()
        and (df["retained_gain_share"] > 0).all(),
        f"Invalid retained gain: {context}",
    )

    require(
        df["selected_features"].nunique() == 1,
        f"Inconsistent selected features: {context}",
    )

    require(
        df["retained_gain_share"].nunique() == 1,
        f"Inconsistent retained gain: {context}",
    )

    for _, row in df.iterrows():

        selected = row["selected_features"].split("|")

        require(
            len(selected) == N_FEATURES
            and len(set(selected)) == N_FEATURES,
            f"Invalid selected features: {context}",
        )

        require(
            sum(
                name.startswith("Noise_")
                for name in selected
            ) == row["n_selected_noise_features"],
            f"Invalid noise feature count: {context}",
        )

    print(f"Validated {context}: PASS")


def load_robustness_results():
    """Load and validate all robustness result files."""

    frames = []

    for seed in SEEDS:

        for scenario in SCENARIOS:

            path = (
                RESULTS
                / scenario
                / f"seed_{seed}"
                / DATASET
                / "results.csv"
            )

            require(
                path.is_file(),
                f"Missing result file: {path}",
            )

            df = pd.read_csv(path)

            validate_results(df, scenario, seed)

            frames.append(df)

    results = pd.concat(
        frames,
        ignore_index=True,
    )

    require(
        len(results) == 100,
        "Expected exactly 100 robustness configurations",
    )

    require(
        not results.duplicated(
            ["scenario"] + KEYS
        ).any(),
        "Duplicate robustness configurations",
    )

    return results


def load_clean_references():
    """Load the selected clean book-based configurations."""

    path = (
        ANALYSIS_RESULTS
        / DATASET
        / "book_baseline"
        / f"{DATASET}_book_baseline_combined.csv"
    )

    clean = pd.read_csv(path)

    require(
        len(clean) == 90,
        "Expected 90 clean configurations",
    )

    clean = clean.loc[
        (clean["learning_rate"] == LEARNING_RATE)
        & (clean["n_selected_features"] == N_FEATURES)
        & (clean["max_depth"].isin(DEPTHS))
    ].copy()

    require(
        len(clean) == 10,
        "Expected ten clean reference configurations",
    )

    require(
        set(clean["seed"]) == set(SEEDS),
        "Incorrect clean reference seeds",
    )

    require(
        not clean.duplicated(KEYS).any(),
        "Duplicate clean references",
    )

    require(
        np.isfinite(
            clean[METRICS].to_numpy(dtype=float)
        ).all(),
        "Invalid clean reference metrics",
    )

    require(
        (clean["rmse"] > 0).all()
        and (clean["memory_bits"] > 0).all(),
        "Invalid clean reference denominators",
    )

    return clean


def attach_references(results, references, reference_type):
    """Match each configuration to its corresponding reference."""

    reference_data = references[
        KEYS + REFERENCE_COLUMNS
    ].copy()

    reference_data = reference_data.rename(
        columns={
            column: f"{column}_reference"
            for column in REFERENCE_COLUMNS
        }
    )

    combined = results.merge(
        reference_data,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    require(
        (combined["_merge"] == "both").all(),
        f"Missing references: {reference_type}",
    )

    combined = combined.drop(columns="_merge")

    combined["reference_type"] = reference_type

    require(
        (combined["rmse_reference"] > 0).all()
        and (combined["memory_bits_reference"] > 0).all(),
        "Invalid reference denominators",
    )

    # Calculate absolute and relative performance changes.
    combined["rmse_difference"] = (
        combined["rmse"]
        - combined["rmse_reference"]
    )

    combined["rmse_change_pct"] = (
        100
        * combined["rmse_difference"]
        / combined["rmse_reference"]
    )

    combined["r2_difference"] = (
        combined["r2"]
        - combined["r2_reference"]
    )

    # Calculate absolute and relative memory changes.
    combined["memory_difference_bits"] = (
        combined["memory_bits"]
        - combined["memory_bits_reference"]
    )

    combined["memory_change_pct"] = (
        100
        * combined["memory_difference_bits"]
        / combined["memory_bits_reference"]
    )

    # Measure changes in the final number of trees.
    combined["tree_difference"] = (
        combined["actual_trees"]
        - combined["actual_trees_reference"]
    )

    combined["tree_change_pct"] = (
        100
        * combined["tree_difference"]
        / combined["actual_trees_reference"]
    )

    combined["same_selected_features"] = (
        combined["selected_features"]
        == combined["selected_features_reference"]
    )

    return combined


def compare_with_references(results):
    """Compare robustness models against appropriate references."""

    clean = load_clean_references()

    # Use clean references for noise and training subset experiments.
    standard = results.loc[
        ~results["scenario"].str.startswith(
            "distribution_shift"
        )
    ].copy()

    require(
        len(standard) == 80,
        "Expected 80 standard robustness configurations",
    )

    standard = attach_references(
        standard,
        clean,
        "original_clean",
    )

    # Use matched geographical controls for distribution shift.
    geographical = results.loc[
        results["scenario"].str.startswith(
            "distribution_shift"
        )
    ].copy()

    controls = geographical.loc[
        geographical["scenario"]
        == "distribution_shift_control"
    ].copy()

    shifted = geographical.loc[
        geographical["scenario"]
        == "distribution_shift_shift"
    ].copy()

    require(
        len(controls) == 10 and len(shifted) == 10,
        "Expected ten geographical control and shift pairs",
    )

    # Verify that matched geographical pairs use equal sample counts.
    matched = shifted.merge(
        controls,
        on=KEYS,
        suffixes=("_shift", "_control"),
        validate="one_to_one",
    )

    require(
        len(matched) == 10,
        "Incomplete geographical pairs",
    )

    for column in [
        "n_train_samples",
        "n_validation_samples",
        "n_test_samples",
    ]:

        require(
            (
                matched[f"{column}_shift"]
                == matched[f"{column}_control"]
            ).all(),
            f"Geographical sample count mismatch: {column}",
        )

    # Retain control rows with zero changes relative to themselves.
    geographical = attach_references(
        geographical,
        controls,
        "matched_control",
    )

    combined = pd.concat(
        [standard, geographical],
        ignore_index=True,
    )

    require(
        len(combined) == 100,
        "Incorrect combined result count",
    )

    require(
        not combined.isna().any().any(),
        "Missing values after reference matching",
    )

    require(
        not combined.duplicated(
            ["scenario"] + KEYS
        ).any(),
        "Duplicate combined configurations",
    )

    return combined.sort_values(
        ["scenario", "seed", "max_depth"]
    ).reset_index(drop=True)


def summarize_results(combined):
    """Summarize robustness across the five seeds."""

    summary = combined.groupby(
        ["scenario", "max_depth"],
        sort=False,
    ).agg(
        n_seeds=("seed", "nunique"),
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_rmse_change_pct=(
            "rmse_change_pct",
            "mean",
        ),
        std_rmse_change_pct=(
            "rmse_change_pct",
            "std",
        ),
        mean_r2=("r2", "mean"),
        mean_r2_difference=(
            "r2_difference",
            "mean",
        ),
        mean_memory_bits=(
            "memory_bits",
            "mean",
        ),
        mean_memory_change_pct=(
            "memory_change_pct",
            "mean",
        ),
        mean_actual_trees=(
            "actual_trees",
            "mean",
        ),
        mean_tree_change_pct=(
            "tree_change_pct",
            "mean",
        ),
        early_stopping_count=(
            "early_stopping_triggered",
            "sum",
        ),
    ).reset_index()

    summary["mean_memory_kib"] = (
        summary["mean_memory_bits"] / 8192
    )

    require(
        len(summary) == 20,
        "Expected twenty aggregated configurations",
    )

    require(
        (summary["n_seeds"] == 5).all(),
        "Missing seeds in aggregated results",
    )

    return summary


def inspect_noise_results(combined):
    """Check whether noise features affect the final models."""

    noise = combined.loc[
        combined["scenario"].str.startswith(
            "noise_features"
        )
    ]

    require(
        len(noise) == 30,
        "Expected thirty noise feature configurations",
    )

    print("\nNoise feature robustness:")

    for column in [
        "best_iteration",
        "actual_trees",
        "validation_rmse",
        "mse",
        "rmse",
        "r2",
        "memory_bits",
    ]:

        equal = np.isclose(
            noise[column],
            noise[f"{column}_reference"],
            rtol=1e-12,
            atol=1e-12,
        )

        print(
            f"{column:20s}: "
            f"{equal.sum()}/{len(noise)} match"
        )

    print(
        "Configurations without selected noise features: "
        f"{(noise['n_selected_noise_features'] == 0).sum()}"
        f"/{len(noise)}"
    )


def main():

    results = load_robustness_results()

    combined = compare_with_references(results)

    summary = summarize_results(combined)

    # Create the dataset-specific book baseline output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "book_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_path = (
        output_dir
        / f"{DATASET}_book_baseline_robustness_combined.csv"
    )

    summary_path = (
        output_dir
        / f"{DATASET}_book_baseline_robustness_summary.csv"
    )

    # Save the combined and aggregated results.
    for df, path in [
        (combined, combined_path),
        (summary, summary_path),
    ]:

        temporary_path = path.with_suffix(".tmp")

        df.to_csv(
            temporary_path,
            index=False,
        )

        temporary_path.replace(path)

    print("\nCombined robustness results:")
    print(f"Configurations: {len(combined)}")
    print(f"Columns: {len(combined.columns)}")

    print("\nReference types:")
    print(
        combined["reference_type"].value_counts()
        .to_string()
    )

    inspect_noise_results(combined)

    print("\nEarly stopping frequency:")
    print(
        combined.groupby(
            ["scenario", "max_depth"]
        )["early_stopping_triggered"]
        .sum()
        .unstack()
        .to_string()
    )

    print(
        "\nTotal configurations with early stopping: "
        f"{combined['early_stopping_triggered'].sum()}"
        f"/{len(combined)}"
    )

    display_columns = [
        "scenario",
        "max_depth",
        "mean_rmse",
        "mean_rmse_change_pct",
        "std_rmse_change_pct",
        "mean_memory_kib",
        "mean_memory_change_pct",
        "mean_actual_trees",
        "early_stopping_count",
    ]

    print("\nRobustness summary:")
    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(f"\nCombined results saved to: {combined_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
