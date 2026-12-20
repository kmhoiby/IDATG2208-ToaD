# AI assistance (ChatGPT):
# Assisted with validation of dataset integrity and training-validation
# separation.
# See the AI declaration in the report appendix.

import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "experiments" / "data"

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]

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


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def load_data(path, n_features):
    """Load a dataset using the original feature indexing."""

    X, y = load_svmlight_file(
        str(path),
        zero_based=False,
        n_features=n_features,
    )

    X = X.toarray()

    require(
        np.isfinite(X).all() and np.isfinite(y).all(),
        f"Non-finite values in {path}",
    )

    return X, y


def calculate_checksum(path):
    """Calculate the SHA256 checksum of a file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_dataset(scenario, seed):
    """Validate one robustness dataset and its validation split."""

    n_features, n_train = SCENARIOS[scenario]

    source_dir = (
        DATA
        / "robustness"
        / scenario
        / f"seed_{seed}"
    )

    target_dir = (
        DATA
        / "book_baseline"
        / "robustness"
        / scenario
        / f"seed_{seed}"
    )

    # Determine the expected test and validation sizes.
    n_test = (
        SHIFT_TEST_COUNTS[seed]
        if scenario.startswith("distribution_shift")
        else 4128
    )

    n_valid = int(np.ceil(n_train * 0.2))
    n_inner_train = n_train - n_valid

    # Load the original perturbed datasets.
    X_original, y_original = load_data(
        source_dir / f"{DATASET}.train",
        n_features,
    )

    X_test, y_test = load_data(
        source_dir / f"{DATASET}.test",
        n_features,
    )

    # Load the generated training and validation datasets.
    X_train, y_train = load_data(
        target_dir / f"{DATASET}.train",
        n_features,
    )

    X_valid, y_valid = load_data(
        target_dir / f"{DATASET}.valid",
        n_features,
    )

    # Verify dataset dimensions.
    require(
        X_original.shape == (n_train, n_features)
        and y_original.shape == (n_train,),
        "Incorrect original training dimensions",
    )

    require(
        X_test.shape == (n_test, n_features)
        and y_test.shape == (n_test,),
        "Incorrect test dimensions",
    )

    require(
        X_train.shape == (n_inner_train, n_features)
        and y_train.shape == (n_inner_train,),
        "Incorrect inner training dimensions",
    )

    require(
        X_valid.shape == (n_valid, n_features)
        and y_valid.shape == (n_valid,),
        "Incorrect validation dimensions",
    )

    print("Dataset dimensions: PASS")

    # Load the saved split indices.
    train_indices = np.load(
        target_dir / "train_indices.npy",
        allow_pickle=False,
    )

    valid_indices = np.load(
        target_dir / "valid_indices.npy",
        allow_pickle=False,
    )

    require(
        train_indices.shape == (n_inner_train,)
        and valid_indices.shape == (n_valid,),
        "Incorrect index dimensions",
    )

    require(
        np.issubdtype(train_indices.dtype, np.integer)
        and np.issubdtype(valid_indices.dtype, np.integer),
        "Invalid index data type",
    )

    # Verify that the split is disjoint and exhaustive.
    require(
        np.intersect1d(
            train_indices,
            valid_indices,
        ).size == 0,
        "Training and validation overlap",
    )

    all_indices = np.concatenate(
        [train_indices, valid_indices]
    )

    require(
        np.array_equal(
            np.sort(all_indices),
            np.arange(n_train),
        ),
        "Missing, duplicated or invalid indices",
    )

    print("Disjoint and exhaustive split: PASS")

    # Verify that all features and targets match the source.
    require(
        np.array_equal(
            X_train,
            X_original[train_indices],
        ),
        "Training features do not match",
    )

    require(
        np.array_equal(
            y_train,
            y_original[train_indices],
        ),
        "Training targets do not match",
    )

    require(
        np.array_equal(
            X_valid,
            X_original[valid_indices],
        ),
        "Validation features do not match",
    )

    require(
        np.array_equal(
            y_valid,
            y_original[valid_indices],
        ),
        "Validation targets do not match",
    )

    print("Exact feature and target equality: PASS")

    # Independently reproduce the deterministic split.
    expected_train, expected_valid = train_test_split(
        np.arange(n_train),
        test_size=0.2,
        random_state=seed,
        shuffle=True,
    )

    require(
        np.array_equal(
            train_indices,
            np.sort(expected_train),
        ),
        "Training split is not reproducible",
    )

    require(
        np.array_equal(
            valid_indices,
            np.sort(expected_valid),
        ),
        "Validation split is not reproducible",
    )

    print("Deterministic split: PASS")

    # Verify that the original full training pool is preserved.
    require(
        calculate_checksum(
            source_dir / f"{DATASET}.train"
        )
        == calculate_checksum(
            target_dir / f"{DATASET}.full_train"
        ),
        "Full training checksum mismatch",
    )

    print("Full training checksum: PASS")

    # Verify that the original test dataset is unchanged.
    require(
        calculate_checksum(
            source_dir / f"{DATASET}.test"
        )
        == calculate_checksum(
            target_dir / f"{DATASET}.test"
        ),
        "Test checksum mismatch",
    )

    print("Test checksum: PASS")

    # Verify identical split indices for full-size perturbations.
    if scenario.startswith(("noise_features", "label_noise")):

        clean_dir = (
            DATA
            / "book_baseline"
            / f"seed_{seed}"
        )

        clean_train = np.load(
            clean_dir / "train_indices.npy",
            allow_pickle=False,
        )

        clean_valid = np.load(
            clean_dir / "valid_indices.npy",
            allow_pickle=False,
        )

        require(
            np.array_equal(train_indices, clean_train)
            and np.array_equal(valid_indices, clean_valid),
            "Split differs from the clean experiment",
        )

        print("Clean split consistency: PASS")

    print(f"Features: {n_features}")
    print(f"Inner training samples: {n_inner_train}")
    print(f"Validation samples: {n_valid}")
    print(f"Full training samples: {n_train}")
    print(f"Test samples: {n_test}")

    print(f"Scenario {scenario}, seed {seed}: PASS")


def main():

    parser = argparse.ArgumentParser(
        description="Validate book-based robustness datasets"
    )

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS),
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42,
    )

    args = parser.parse_args()

    verify_dataset(args.scenario, args.seed)


if __name__ == "__main__":
    main()
