# AI assistance (ChatGPT):
# Assisted with result validation, aggregation and comparisons against
# matched reference models.
# See the AI declaration in the report appendix.


from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "robustness"
ANALYSIS_RESULTS = ROOT / "analysis" / "results"

DATASET = "california_housing"

SEEDS = [42, 43, 44, 45, 46]

# Define the supported robustness experiments and their levels.
# Each experiment is evaluated using the same model configurations.
EXPERIMENTS = {
    "noise_features": [4, 8, 16],
    "label_noise": [10, 20],
    "training_subset": [10, 25, 50],
}

MODEL_SIZES = [
    (32, 2),
    (128, 4),
    (256, 8),
]

TOAD_PENALTIES = [
    (0, 0),
    (16, 0),
    (0, 0.25),
    (16, 0.25),
]

KEYS = [
    "model",
    "seed",
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
]

METRICS = [
    "rmse",
    "mse",
    "r2",
    "memory_bits",
]


def expected_configurations(seed):

    expected = set()

    for trees, depth in MODEL_SIZES:

        expected.add(
            ("LightGBM", seed, trees, depth, 0, 0, 0)
        )

        for fp, tp in TOAD_PENALTIES:

            expected.add(
                ("ToaD", seed, trees, depth, fp, tp, 6400000)
            )

    return expected


def validate_results(df, seed, path):

    if len(df) != 15:
        raise ValueError(
            f"Expected 15 models in {path}, found {len(df)}"
        )

    if not (df["seed"] == seed).all():
        raise ValueError(f"Incorrect seed in {path}")

    if df.duplicated(subset=KEYS).any():
        raise ValueError(f"Duplicate configurations in {path}")

    actual = set(
        df[KEYS].itertuples(index=False, name=None)
    )

    expected = expected_configurations(seed)

    if actual != expected:
        raise ValueError(
            f"Incorrect model configurations in {path}"
        )

    if not np.isfinite(df[METRICS].to_numpy()).all():
        raise ValueError(f"Invalid numerical values in {path}")

    if not (df["memory_bits"] > 0).all():
        raise ValueError(f"Invalid memory values in {path}")

    if not (df["rmse"] >= 0).all():
        raise ValueError(f"Invalid RMSE values in {path}")

    np.testing.assert_allclose(
        df["mse"],
        df["rmse"] ** 2,
        rtol=1e-10,
        atol=1e-12,
    )



def load_robustness_results():
    """Load and validate results from all robustness experiments."""

    frames = []

    # Iterate over all supported experiments and their levels.
    for experiment, levels in EXPERIMENTS.items():

        for level in levels:

            # Construct the scenario name used by the training script.
            scenario = f"{experiment}_{level}"

            for seed in SEEDS:

                # Locate the result file for this scenario and seed.
                result_file = (
                    RESULTS
                    / scenario
                    / f"seed_{seed}"
                    / DATASET
                    / "results.csv"
                )

                # Reject incomplete experiments with missing result files.
                if not result_file.is_file():
                    raise FileNotFoundError(
                        f"Missing result file: {result_file}"
                    )

                df = pd.read_csv(result_file)

                # Validate model counts, configurations, seeds,
                # duplicates, and numerical result values.
                # Include the file path for informative error messages.
                validate_results(df, seed, path=result_file)

                # Add experiment metadata for later analysis.
                df["experiment"] = experiment
                df["scenario"] = scenario
                df["level"] = level

                frames.append(df)

                print(
                    f"Validated: {scenario}, "
                    f"seed {seed}, {len(df)} models"
                )

    # Combine all validated robustness results.
    combined = pd.concat(frames, ignore_index=True)

    # Calculate the expected number of models dynamically.
    n_scenarios = sum(
        len(levels) for levels in EXPERIMENTS.values()
    )

    n_models_per_seed = len(
        expected_configurations(SEEDS[0])
    )

    expected_rows = (
        n_scenarios
        * len(SEEDS)
        * n_models_per_seed
    )

    # Verify that all expected models are present.
    if len(combined) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} models, "
            f"but found {len(combined)}"
        )

    # Reject duplicate configurations within the same scenario.
    if combined.duplicated(
        subset=["scenario"] + KEYS
    ).any():
        raise ValueError(
            "Duplicate robustness configurations detected."
        )

    return combined



def compare_with_clean(robustness):

    clean_path = (
        ANALYSIS_RESULTS
        / DATASET
        / "baseline"
        / f"{DATASET}_combined.csv"
    )

    if not clean_path.is_file():
        raise FileNotFoundError(clean_path)

    clean = pd.read_csv(clean_path)

    if clean.duplicated(subset=KEYS).any():
        raise ValueError("Duplicate clean configurations")

    clean = clean[
        KEYS + ["rmse", "r2", "memory_bits"]
    ].rename(
        columns={
            "rmse": "rmse_clean",
            "r2": "r2_clean",
            "memory_bits": "memory_bits_clean",
        }
    )

    paired = robustness.merge(
        clean,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not (paired["_merge"] == "both").all():
        raise ValueError(
            "Some robustness models have no clean reference"
        )

    paired = paired.drop(columns="_merge")

    if len(paired) != len(robustness):
        raise ValueError("Incorrect number of matched models")

    clean_metrics = [
        "rmse_clean",
        "r2_clean",
        "memory_bits_clean",
    ]

    if not np.isfinite(
        paired[clean_metrics].to_numpy()
    ).all():
        raise ValueError("Invalid clean reference values")

    if not (paired["rmse_clean"] > 0).all():
        raise ValueError("Invalid clean RMSE")

    if not (paired["memory_bits_clean"] > 0).all():
        raise ValueError("Invalid clean memory")

    paired["rmse_difference"] = (
        paired["rmse"] - paired["rmse_clean"]
    )

    paired["rmse_change_pct"] = (
        paired["rmse_difference"]
        / paired["rmse_clean"]
        * 100
    )

    paired["r2_difference"] = (
        paired["r2"] - paired["r2_clean"]
    )

    paired["memory_difference_bits"] = (
        paired["memory_bits"]
        - paired["memory_bits_clean"]
    )

    paired["memory_change_pct"] = (
        paired["memory_difference_bits"]
        / paired["memory_bits_clean"]
        * 100
    )

    return paired


def load_distribution_shift_results():
    """Load and validate all geographical experiment results."""

    frames = []

    for mode in ["control", "shift"]:

        scenario = f"distribution_shift_{mode}"

        for seed in SEEDS:

            # Locate the result file for the current scenario.
            result_file = (
                RESULTS
                / scenario
                / f"seed_{seed}"
                / DATASET
                / "results.csv"
            )

            # Verify that the result file exists.
            if not result_file.is_file():
                raise FileNotFoundError(result_file)

            # Load and validate the model results.
            df = pd.read_csv(result_file)

            validate_results(
                df,
                seed=seed,
                path=result_file,
            )

            # Add experiment metadata.
            df["experiment"] = "distribution_shift"
            df["scenario"] = scenario
            df["level"] = 0 if mode == "control" else 1

            frames.append(df)

    # Combine all geographical experiment results.
    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    expected_rows = (
        2
        * len(SEEDS)
        * len(expected_configurations(SEEDS[0]))
    )

    # Verify the expected number of model results.
    if len(combined) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} distribution shift results, "
            f"but found {len(combined)}"
        )

    # Verify that no model configuration occurs more than once
    # within the same scenario.
    if combined.duplicated(
        subset=["scenario"] + KEYS
    ).any():
        raise ValueError(
            "Duplicate distribution shift configurations found"
        )

    print(
        f"Loaded {len(combined)} distribution shift results"
    )

    return combined


def compare_with_matched_control(df):
    """Compare geographical models with their matched controls."""

    # Extract the matched control models.
    control = df.loc[
        df["scenario"] == "distribution_shift_control",
        KEYS + ["rmse", "r2", "memory_bits"],
    ].copy()

    # Verify the expected number of control models.
    expected_controls = (
        len(SEEDS)
        * len(expected_configurations(SEEDS[0]))
    )

    if len(control) != expected_controls:
        raise ValueError(
            f"Expected {expected_controls} control models, "
            f"but found {len(control)}"
        )

    # Verify that every control configuration is unique.
    if control.duplicated(subset=KEYS).any():
        raise ValueError(
            "Duplicate matched control configurations found"
        )

    # Rename the control metrics before merging.
    control = control.rename(
        columns={
            "rmse": "rmse_reference",
            "r2": "r2_reference",
            "memory_bits": "memory_bits_reference",
        }
    )

    # Match every model with its corresponding control.
    merged = df.merge(
        control,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    # Verify that every model has a matched reference.
    if not (merged["_merge"] == "both").all():
        raise ValueError(
            "Missing matched control references"
        )

    if len(merged) != len(df):
        raise ValueError(
            "Unexpected row count after control merge"
        )

    merged = merged.drop(columns="_merge")

    # Verify that reference metrics are valid.
    reference_columns = [
        "rmse_reference",
        "r2_reference",
        "memory_bits_reference",
    ]

    if not np.isfinite(
        merged[reference_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite matched control metrics found"
        )

    if (merged["rmse_reference"] <= 0).any():
        raise ValueError(
            "Non-positive matched control RMSE found"
        )

    if (merged["memory_bits_reference"] <= 0).any():
        raise ValueError(
            "Non-positive matched control memory found"
        )

    # Identify the reference type explicitly.
    merged["reference_type"] = "matched_control"

    # Calculate absolute and relative RMSE changes.
    merged["rmse_difference"] = (
        merged["rmse"]
        - merged["rmse_reference"]
    )

    merged["rmse_change_pct"] = (
        merged["rmse_difference"]
        / merged["rmse_reference"]
    ) * 100

    # Calculate the absolute R-squared change.
    merged["r2_difference"] = (
        merged["r2"]
        - merged["r2_reference"]
    )

    # Calculate absolute and relative memory changes.
    merged["memory_difference_bits"] = (
        merged["memory_bits"]
        - merged["memory_bits_reference"]
    )

    merged["memory_change_pct"] = (
        merged["memory_difference_bits"]
        / merged["memory_bits_reference"]
    ) * 100

    # Verify that all calculated differences are finite.
    difference_columns = [
        "rmse_difference",
        "rmse_change_pct",
        "r2_difference",
        "memory_difference_bits",
        "memory_change_pct",
    ]

    if not np.isfinite(
        merged[difference_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite distribution shift differences found"
        )

    # Control models must have zero change relative to themselves.
    control_rows = merged["level"] == 0

    if not (
        merged.loc[control_rows, difference_columns] == 0
    ).all().all():
        raise ValueError(
            "Matched control models have non-zero differences"
        )

    print(
        f"Matched control references: {expected_controls}"
    )

    print(
        f"Distribution shift comparisons: {len(merged)}"
    )

    return merged




def main():
    """Combine all California Housing robustness results."""

    # Load the original robustness experiments.
    original = load_robustness_results()

    # Compare the original experiments with the clean models.
    original = compare_with_clean(original)

    # Add a common reference representation.
    original["reference_type"] = "original_clean"

    original["rmse_reference"] = original["rmse_clean"]
    original["r2_reference"] = original["r2_clean"]

    original["memory_bits_reference"] = (
        original["memory_bits_clean"]
    )

    # Load and compare the geographical experiment results.
    geographical = load_distribution_shift_results()

    geographical = compare_with_matched_control(
        geographical
    )

    # Combine all robustness experiments.
    combined = pd.concat(
        [original, geographical],
        ignore_index=True,
    )

    # Calculate the expected total number of results.
    expected_rows = len(original) + len(geographical)

    if len(combined) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} combined results, "
            f"but found {len(combined)}"
        )

    # Verify that all scenario configurations are unique.
    if combined.duplicated(
        subset=["scenario"] + KEYS
    ).any():
        raise ValueError(
            "Duplicate combined robustness configurations found"
        )

    # Verify that all reference and difference metrics are finite.
    required_columns = [
        "rmse_reference",
        "r2_reference",
        "memory_bits_reference",
        "rmse_difference",
        "rmse_change_pct",
        "r2_difference",
        "memory_difference_bits",
        "memory_change_pct",
    ]

    if not np.isfinite(
        combined[required_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite reference or difference metrics found"
        )

    # Save the combined robustness results.
    # Create the dataset-specific robustness output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_dir
        / f"{DATASET}_robustness_combined.csv"
    )

    combined.to_csv(
        output_file,
        index=False,
    )

    # Display the combined result summary.
    print("\nCombined robustness results:")
    print(f"Shape: {combined.shape}")

    print("\nResults per experiment:")
    print(combined["experiment"].value_counts())

    print("\nResults per scenario:")
    print(combined["scenario"].value_counts())

    print("\nResults per reference type:")
    print(combined["reference_type"].value_counts())

    print("\nResults per model:")
    print(combined["model"].value_counts())

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
