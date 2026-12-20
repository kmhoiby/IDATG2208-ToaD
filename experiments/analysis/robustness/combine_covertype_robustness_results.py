# AI assistance (ChatGPT):
# Assisted with result validation, aggregation and comparisons against
# matched reference models.
# See the AI declaration in the report appendix.


from pathlib import Path

import numpy as np
import pandas as pd


# Define project directories.
ANALYSIS_DIR = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ANALYSIS_DIR.parent

RESULTS_DIR = EXPERIMENTS_DIR / "results" / "robustness"

CLEAN_FILE = (
    ANALYSIS_DIR / "results" / "covtype" / "baseline"
    / "covtype_combined.csv"
)

OUTPUT_FILE = (
    ANALYSIS_DIR / "results" / "covtype" / "robustness"
    / "covertype_robustness_combined.csv"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]

EXPERIMENTS = {
    "noise_features": [4, 8, 16],
    "label_noise": [10, 20],
    "training_subset": [10, 25, 50],
}

MODEL_SIZES = [(32, 2), (128, 4), (256, 8)]
TOAD_PENALTIES = [(0, 0), (16, 0), (0, 0.25), (16, 0.25)]

KEYS = [
    "model",
    "seed",
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
]

METRICS = ["accuracy", "roc_auc", "memory_bits"]


def expected_configurations(seed):
    """Build the expected model configurations for one seed."""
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
    """Validate all models and measurements for one scenario."""
    if len(df) != 15:
        raise ValueError(f"Expected 15 models in {path}")

    if not (df["seed"] == seed).all():
        raise ValueError(f"Incorrect seed in {path}")

    if df.duplicated(subset=KEYS).any():
        raise ValueError(f"Duplicate configurations in {path}")

    actual = set(
        df[KEYS].itertuples(index=False, name=None)
    )

    if actual != expected_configurations(seed):
        raise ValueError(f"Unexpected configurations in {path}")

    if not np.isfinite(df[METRICS].to_numpy()).all():
        raise ValueError(f"Invalid measurements in {path}")

    if not df["accuracy"].between(0, 1).all():
        raise ValueError(f"Invalid accuracy in {path}")

    if not df["roc_auc"].between(0, 1).all():
        raise ValueError(f"Invalid ROC AUC in {path}")

    if not (df["memory_bits"] > 0).all():
        raise ValueError(f"Invalid memory estimates in {path}")


def load_scenario(experiment, level, seed):
    """Load one completed robustness experiment."""
    scenario = f"{experiment}_{level}"

    path = (
        RESULTS_DIR
        / scenario
        / f"seed_{seed}"
        / "covtype"
        / "results.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    validate_results(df, seed, path)

    df["experiment"] = experiment
    df["scenario"] = scenario
    df["level"] = level

    return df


def add_reference_comparison(df, reference):
    """Match models and calculate changes from a reference."""
    reference_columns = KEYS + METRICS

    if reference.duplicated(subset=KEYS).any():
        raise ValueError("Duplicate reference configurations")

    ref = reference[reference_columns].rename(
        columns={
            metric: f"{metric}_reference"
            for metric in METRICS
        }
    )

    paired = df.merge(
        ref,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if len(paired) != len(df):
        raise ValueError("Incorrect number of matched models")

    if not (paired["_merge"] == "both").all():
        raise ValueError("Missing reference models")

    paired = paired.drop(columns="_merge")

    reference_metrics = [
        f"{metric}_reference" for metric in METRICS
    ]

    if not np.isfinite(
        paired[reference_metrics].to_numpy()
    ).all():
        raise ValueError("Invalid reference measurements")

    # Accuracy differences are measured in percentage points.
    paired["accuracy_difference_pp"] = (
        paired["accuracy"]
        - paired["accuracy_reference"]
    ) * 100

    # AUC difference is an absolute difference on the 0-1 scale.
    paired["auc_difference"] = (
        paired["roc_auc"]
        - paired["roc_auc_reference"]
    )

    # Memory changes use theoretical representation estimates.
    paired["memory_change_pct"] = (
        paired["memory_bits"]
        / paired["memory_bits_reference"]
        - 1
    ) * 100

    difference_columns = [
        "accuracy_difference_pp",
        "auc_difference",
        "memory_change_pct",
    ]

    if not np.isfinite(
        paired[difference_columns].to_numpy()
    ).all():
        raise ValueError("Invalid calculated differences")

    return paired


def main():
    """Combine and validate all Covertype robustness results."""
    if not CLEAN_FILE.is_file():
        raise FileNotFoundError(CLEAN_FILE)

    clean = pd.read_csv(CLEAN_FILE)

    if clean.duplicated(subset=KEYS).any():
        raise ValueError("Duplicate clean configurations")

    if not np.isfinite(clean[METRICS].to_numpy()).all():
        raise ValueError("Invalid clean measurements")

    frames = []

    # Compare noise and subset experiments with clean models.
    for experiment, levels in EXPERIMENTS.items():
        for level in levels:
            for seed in SEEDS:
                df = load_scenario(experiment, level, seed)

                paired = add_reference_comparison(df, clean)
                paired["reference_type"] = "original_clean"

                frames.append(paired)

                print(
                    f"Validated: {experiment}_{level}, seed {seed}"
                )

    # Distribution shift uses matched control models.
    for seed in SEEDS:
        control = load_scenario(
            "distribution_shift", "control", seed
        )

        shift = load_scenario(
            "distribution_shift", "shift", seed
        )

        control_reference = control[KEYS + METRICS].copy()

        for df in [control, shift]:
            paired = add_reference_comparison(
                df, control_reference
            )

            paired["reference_type"] = "matched_control"
            frames.append(paired)

        print(f"Validated: distribution shift, seed {seed}")

    # Combine all 50 scenarios and five seeds.
    combined = pd.concat(frames, ignore_index=True)

    if len(combined) != 750:
        raise ValueError(
            f"Expected 750 models, found {len(combined)}"
        )

    if combined.duplicated(
        subset=["scenario"] + KEYS
    ).any():
        raise ValueError("Duplicate robustness configurations")

    # Control models must match themselves exactly.
    control_rows = combined[
        combined["scenario"] == "distribution_shift_control"
    ]

    if not np.allclose(
        control_rows[
            ["accuracy_difference_pp",
             "auc_difference",
             "memory_change_pct"]
        ],
        0,
        atol=1e-10,
    ):
        raise ValueError("Control/reference comparison failed")

    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nCombined results saved to:", OUTPUT_FILE)
    print("Total models:", len(combined))

    print("\nModels by type:")
    print(combined["model"].value_counts())

    print("\nResults per experiment:")
    print(combined["experiment"].value_counts())

    print("\nReference types:")
    print(combined["reference_type"].value_counts())


if __name__ == "__main__":
    main()
