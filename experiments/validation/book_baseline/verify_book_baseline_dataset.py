# AI assistance (ChatGPT):
# Assisted with validation of dataset partitions and preservation of
# original test data.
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
N_FEATURES = 8
N_TRAIN = 16512
N_TEST = 4128
N_INNER_TRAIN = 13209
N_VALID = 3303


def load_data(path):
    """Load a dataset using the original feature indexing."""

    X, y = load_svmlight_file(
        str(path),
        zero_based=False,
        n_features=N_FEATURES,
    )

    return X.toarray(), y


def calculate_checksum(path):
    """Calculate the SHA-256 checksum of a file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def verify_seed(seed):
    """Validate the generated datasets for one seed."""

    original_dir = DATA / f"seed_{seed}"

    book_dir = (
        DATA / "book_baseline" / f"seed_{seed}"
    )

    # Load the original training and test datasets.
    X_original, y_original = load_data(
        original_dir / f"{DATASET}.train"
    )

    X_test, y_test = load_data(
        original_dir / f"{DATASET}.test"
    )

    # Load the generated training and validation datasets.
    X_train, y_train = load_data(
        book_dir / f"{DATASET}.train"
    )

    X_valid, y_valid = load_data(
        book_dir / f"{DATASET}.valid"
    )

    # Load the saved split indices.
    train_indices = np.load(
        book_dir / "train_indices.npy",
        allow_pickle=False,
    )

    valid_indices = np.load(
        book_dir / "valid_indices.npy",
        allow_pickle=False,
    )

    # Verify dataset dimensions.
    require(
        X_original.shape == (N_TRAIN, N_FEATURES),
        "Unexpected original training shape",
    )

    require(
        X_test.shape == (N_TEST, N_FEATURES),
        "Unexpected original test shape",
    )

    require(
        X_train.shape == (N_INNER_TRAIN, N_FEATURES),
        "Unexpected inner training shape",
    )

    require(
        X_valid.shape == (N_VALID, N_FEATURES),
        "Unexpected validation shape",
    )

    print("Dataset dimensions: PASS")

    # Verify index dimensions and data types.
    require(
        train_indices.shape == (N_INNER_TRAIN,),
        "Unexpected training index shape",
    )

    require(
        valid_indices.shape == (N_VALID,),
        "Unexpected validation index shape",
    )

    require(
        np.issubdtype(train_indices.dtype, np.integer)
        and np.issubdtype(valid_indices.dtype, np.integer),
        "Split indices must contain integers",
    )

    # Verify that the subsets do not overlap.
    require(
        np.intersect1d(train_indices, valid_indices).size == 0,
        "Training and validation indices overlap",
    )

    print("Non-overlapping split indices: PASS")

    # Verify that every original observation appears exactly once.
    combined_indices = np.sort(
        np.concatenate((train_indices, valid_indices))
    )

    require(
        np.array_equal(combined_indices, np.arange(N_TRAIN)),
        "Missing or duplicated training observations",
    )

    print("Complete training pool partition: PASS")

    # Verify the saved training features and labels.
    require(
        np.array_equal(X_train, X_original[train_indices]),
        "Training features do not match original observations",
    )

    require(
        np.array_equal(y_train, y_original[train_indices]),
        "Training labels do not match original observations",
    )

    print("Training features and labels: PASS")

    # Verify the saved validation features and labels.
    require(
        np.array_equal(X_valid, X_original[valid_indices]),
        "Validation features do not match original observations",
    )

    require(
        np.array_equal(y_valid, y_original[valid_indices]),
        "Validation labels do not match original observations",
    )

    print("Validation features and labels: PASS")

    # Independently reproduce the expected validation split.
    expected_train, expected_valid = train_test_split(
        np.arange(N_TRAIN),
        test_size=0.2,
        random_state=seed,
        shuffle=True,
    )

    require(
        np.array_equal(
            train_indices,
            np.sort(expected_train),
        ),
        "Training indices are not reproducible",
    )

    require(
        np.array_equal(
            valid_indices,
            np.sort(expected_valid),
        ),
        "Validation indices are not reproducible",
    )

    print("Deterministic validation split: PASS")

    # Verify that the full training pool is unchanged.
    require(
        calculate_checksum(
            original_dir / f"{DATASET}.train"
        )
        == calculate_checksum(
            book_dir / f"{DATASET}.full_train"
        ),
        "Full training dataset has been modified",
    )

    print("Full training checksum: PASS")

    # Verify that the original test dataset is unchanged.
    require(
        calculate_checksum(
            original_dir / f"{DATASET}.test"
        )
        == calculate_checksum(
            book_dir / f"{DATASET}.test"
        ),
        "Test dataset has been modified",
    )

    print("Test dataset checksum: PASS")

    print(f"All validation checks passed for seed {seed}")


def main():
    parser = argparse.ArgumentParser(
        description="Validate book-based baseline datasets"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42,
    )

    args = parser.parse_args()

    print(f"\nValidating seed {args.seed}")
    verify_seed(args.seed)


if __name__ == "__main__":
    main()
