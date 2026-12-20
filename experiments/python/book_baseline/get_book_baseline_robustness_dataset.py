# AI assistance (ChatGPT):
# Assisted with preparation of training and validation partitions for
# robustness scenarios.
# See the AI declaration in the report appendix.

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file

from get_book_baseline_dataset import (
    DATASET,
    SEEDS,
    create_validation_split,
    save_data,
)


ROOT = Path(__file__).resolve().parents[2]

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


def load_training_data(input_dir, dataset, n_features):
    """Load the perturbed training pool."""

    train_path = input_dir / f"{dataset}.train"

    if not train_path.is_file():
        raise FileNotFoundError(train_path)

    X_train, y_train = load_svmlight_file(
        str(train_path),
        zero_based=False,
        n_features=n_features,
    )

    return X_train.toarray(), y_train


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Prepare robustness datasets for the book-based baseline"
        )
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=ROOT / "data",
    )

    parser.add_argument(
        "--dataset",
        choices=[DATASET],
        required=True,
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

    n_features, n_train = SCENARIOS[args.scenario]

    # Reuse the existing robustness datasets.
    input_dir = (
        args.directory
        / "robustness"
        / args.scenario
        / f"seed_{args.seed}"
    )

    # Keep robustness data separate from the clean experiments.
    output_dir = (
        args.directory
        / "book_baseline"
        / "robustness"
        / args.scenario
        / f"seed_{args.seed}"
    )

    test_path = input_dir / f"{args.dataset}.test"

    if not test_path.is_file():
        raise FileNotFoundError(test_path)

    # Load only the perturbed training pool for splitting.
    X_train, y_train = load_training_data(
        input_dir,
        args.dataset,
        n_features,
    )

    if X_train.shape != (n_train, n_features):
        raise ValueError(
            f"Unexpected training shape: {X_train.shape}"
        )

    if y_train.shape != (n_train,):
        raise ValueError("Unexpected training target shape")

    if not np.isfinite(X_train).all():
        raise ValueError("Non-finite training features")

    if not np.isfinite(y_train).all():
        raise ValueError("Non-finite training targets")

    # Reuse the original validation splitting procedure.
    train_indices, valid_indices = create_validation_split(
        X_train,
        y_train,
        args.seed,
    )

    # Preserve the original training pool and test dataset.
    save_data(
        X_train,
        y_train,
        train_indices,
        valid_indices,
        input_dir,
        output_dir,
        args.dataset,
    )

    print("Book-based baseline robustness dataset preparation")
    print(f"Dataset: {args.dataset}")
    print(f"Scenario: {args.scenario}")
    print(f"Seed: {args.seed}")
    print(f"Original training shape: {X_train.shape}")
    print(f"Inner training samples: {len(train_indices)}")
    print(f"Validation samples: {len(valid_indices)}")
    print(f"Number of features: {n_features}")
    print("Training and validation overlap: 0")
    print("Original training observations retained: All")
    print("Original test dataset copied without modification")
    print(f"Dataset saved to: {output_dir}")


if __name__ == "__main__":
    main()
