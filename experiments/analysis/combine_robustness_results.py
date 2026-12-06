
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "robustness"
OUTPUT = Path(__file__).resolve().parent

DATASET = "california_housing"

SEEDS = [42, 43, 44, 45, 46]

NOISE_LEVELS = [4, 8, 16]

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

    frames = []

    for level in NOISE_LEVELS:

        scenario = f"noise_features_{level}"

        for seed in SEEDS:

            path = (
                RESULTS
                / scenario
                / f"seed_{seed}"
                / DATASET
                / "results.csv"
            )

            if not path.is_file():
                raise FileNotFoundError(path)

            df = pd.read_csv(path)

            validate_results(df, seed, path)

            df["experiment"] = "noise_features"
            df["scenario"] = scenario
            df["level"] = level

            frames.append(df)

            print(f"Validated: {scenario}, seed {seed}")

    combined = pd.concat(frames, ignore_index=True)

    expected_count = (
        len(NOISE_LEVELS)
        * len(SEEDS)
        * len(MODEL_SIZES)
        * (1 + len(TOAD_PENALTIES))
    )

    if len(combined) != expected_count:
        raise ValueError("Incorrect total number of models")

    if combined.duplicated(
        subset=["scenario"] + KEYS
    ).any():
        raise ValueError("Duplicate robustness configurations")

    return combined


def compare_with_clean(robustness):

    clean_path = OUTPUT / f"{DATASET}_combined.csv"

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


def main():

    robustness = load_robustness_results()

    print("\nTotal robustness models:", len(robustness))

    combined = compare_with_clean(robustness)

    print("Matched clean references:", len(combined))

    output_file = (
        OUTPUT
        / f"{DATASET}_robustness_combined.csv"
    )

    combined.to_csv(output_file, index=False)

    print("\nModels per scenario and model type:")

    print(
        combined.groupby(
            ["scenario", "model"]
        ).size()
    )

    print("\nModels per scenario and seed:")

    print(
        combined.groupby(
            ["scenario", "seed"]
        ).size()
    )

    print("\nCombined shape:", combined.shape)

    print("\nSaved results to:", output_file)

    print("\nAll robustness result checks passed.")


if __name__ == "__main__":
    main()
