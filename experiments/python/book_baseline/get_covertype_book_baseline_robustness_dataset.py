# AI assistance (ChatGPT):
# Assisted with preparation of training and validation partitions for
# robustness scenarios.
# See the AI declaration in the report appendix.

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file

from get_covertype_book_baseline_dataset import (
    create_validation_split,
    save_data,
)


# Project directories.
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "robustness"
OUTPUT_DIR = ROOT / "data" / "book_baseline" / "covtype" / "robustness"

DATASET = "covtype"
SEEDS = [42, 43, 44, 45, 46]

# Number of input features in each robustness scenario.
SCENARIOS = {
    "noise_features_4": 58,
    "noise_features_8": 62,
    "noise_features_16": 70,
    "label_noise_10": 54,
    "label_noise_20": 54,
    "training_subset_10": 54,
    "training_subset_25": 54,
    "training_subset_50": 54,
    "distribution_shift_control": 54,
    "distribution_shift_shift": 54,
}


def load_training_data(scenario, seed):
    """Load the existing Covertype robustness training data."""

    input_dir = INPUT_DIR / scenario / f"seed_{seed}"
    train_path = input_dir / f"{DATASET}.train"

    if not train_path.is_file():
        raise FileNotFoundError(train_path)

    n_features = SCENARIOS[scenario]

    X_train, y_train = load_svmlight_file(
        str(train_path),
        zero_based=False,
        n_features=n_features,
    )

    X_train = X_train.toarray()

    if not np.isfinite(X_train).all():
        raise ValueError("Training features contain invalid values.")

    if not np.isin(y_train, [0, 1]).all():
        raise ValueError("Expected binary classification labels.")

    print(f"Scenario: {scenario}")
    print(f"Seed: {seed}")
    print(f"Training shape: {X_train.shape}")

    return X_train, y_train


def prepare_dataset(scenario, seed):
    """Prepare a validation split for one robustness scenario."""

    X_train, y_train = load_training_data(scenario, seed)

    train_indices, valid_indices = create_validation_split(
        X_train, y_train, seed
    )

    input_dir = INPUT_DIR / scenario / f"seed_{seed}"
    output_dir = OUTPUT_DIR / scenario / f"seed_{seed}"


    # Prevent overwriting original data through symbolic links.
    for filename in ["covtype.full_train", "covtype.test"]:
        if (output_dir / filename).is_symlink():
            raise RuntimeError(
                f"Refusing to overwrite symbolic link: {filename}"
            )


    save_data(
        X_train,
        y_train,
        train_indices,
        valid_indices,
        input_dir,
        output_dir,
        DATASET,
    )

    print(f"Inner training samples: {len(train_indices)}")
    print(f"Validation samples: {len(valid_indices)}")
    print(f"Dataset saved to: {output_dir}")


def main():
    """Prepare Covertype book baseline robustness data."""

    parser = argparse.ArgumentParser(
        description="Prepare Covertype book baseline robustness datasets"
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
        required=True,
    )

    args = parser.parse_args()

    prepare_dataset(args.scenario, args.seed)


if __name__ == "__main__":
    main()
