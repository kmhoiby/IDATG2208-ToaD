# AI assistance (ChatGPT):
# Assisted with preparation of independent training, validation and test
# partitions.
# See the AI declaration in the report appendix.

import argparse
import shutil
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file, dump_svmlight_file
from sklearn.model_selection import train_test_split


DATASET = "covtype"
SEEDS = [42, 43, 44, 45, 46]
VALIDATION_SIZE = 0.2
N_FEATURES = 54


def load_training_data(input_dir, dataset):
    """Load the original training pool."""

    train_path = input_dir / f"{dataset}.train"

    if not train_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    X_train, y_train = load_svmlight_file(
        str(train_path),
        zero_based=False,
        n_features=N_FEATURES,
    )

    return X_train.toarray(), y_train


def create_validation_split(X_train, y_train, seed):
    """Split the training pool into inner training and validation data."""

    indices = np.arange(len(y_train))

    train_indices, valid_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=seed,
        shuffle=True,
    )

    # Preserve the original relative observation order.
    train_indices = np.sort(train_indices)
    valid_indices = np.sort(valid_indices)

    # Verify that the subsets do not overlap.
    if np.intersect1d(train_indices, valid_indices).size != 0:
        raise ValueError("Training and validation indices overlap")

    # Verify that every original observation is retained.
    combined_indices = np.sort(
        np.concatenate((train_indices, valid_indices))
    )

    if not np.array_equal(combined_indices, indices):
        raise ValueError("The validation split is incomplete")

    return train_indices, valid_indices


def save_data(
    X_train,
    y_train,
    train_indices,
    valid_indices,
    input_dir,
    output_dir,
    dataset,
):
    """Save the validation split and preserve the original datasets."""

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the inner training dataset.
    dump_svmlight_file(
        X_train[train_indices],
        y_train[train_indices],
        str(output_dir / f"{dataset}.train"),
        zero_based=False,
    )

    # Save the validation dataset.
    dump_svmlight_file(
        X_train[valid_indices],
        y_train[valid_indices],
        str(output_dir / f"{dataset}.valid"),
        zero_based=False,
    )

    # Preserve the full training pool for final model fitting.
    shutil.copyfile(
        input_dir / f"{dataset}.train",
        output_dir / f"{dataset}.full_train",
    )

    # Preserve the original test dataset without modification.
    shutil.copyfile(
        input_dir / f"{dataset}.test",
        output_dir / f"{dataset}.test",
    )

    # Save the split indices for reproducibility and validation.
    np.save(
        output_dir / "train_indices.npy",
        train_indices,
    )

    np.save(
        output_dir / "valid_indices.npy",
        valid_indices,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepare datasets for the book-based baseline"
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data",
    )

    parser.add_argument(
        "--dataset",
        choices=[DATASET],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42,
    )

    args = parser.parse_args()

    input_dir = args.directory / f"seed_{args.seed}"

    output_dir = (
        args.directory
        / "book_baseline"
        / "covtype"
        / f"seed_{args.seed}"
    )

    # Verify that the original test dataset exists.
    test_path = input_dir / f"{args.dataset}.test"

    if not test_path.is_file():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    # Load only the original training pool for splitting.
    X_train, y_train = load_training_data(
        input_dir,
        args.dataset,
    )

    if X_train.shape != (464809, N_FEATURES):
        raise ValueError(
            f"Unexpected training shape: {X_train.shape}"
        )

    if not np.isfinite(X_train).all():
        raise ValueError("Training features contain non-finite values")

    if not np.isfinite(y_train).all():
        raise ValueError("Training labels contain non-finite values")

    train_indices, valid_indices = create_validation_split(
        X_train,
        y_train,
        args.seed,
    )

    save_data(
        X_train,
        y_train,
        train_indices,
        valid_indices,
        input_dir,
        output_dir,
        args.dataset,
    )

    # Report dataset preparation results.
    print("Book-based baseline dataset preparation")
    print(f"Dataset: {args.dataset}")
    print(f"Seed: {args.seed}")
    print(f"Original training shape: {X_train.shape}")
    print(f"Inner training samples: {len(train_indices)}")
    print(f"Validation samples: {len(valid_indices)}")
    print(f"Number of features: {X_train.shape[1]}")
    print("Training and validation overlap: 0")
    print("Original training observations retained: All")
    print("Original test dataset copied without modification")
    print(f"Dataset saved to: {output_dir}")


if __name__ == "__main__":
    main()
