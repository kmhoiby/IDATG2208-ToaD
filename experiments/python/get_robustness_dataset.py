
import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_files, dump_svmlight_file


def load_original_data(directory, dataset, seed):
    """Load the original training and test data for a seed."""

    input_dir = directory / f"seed_{seed}"

    train_path = input_dir / f"{dataset}.train"
    test_path = input_dir / f"{dataset}.test"

    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            f"Original dataset not found in {input_dir}"
        )

    X_train, y_train, X_test, y_test = load_svmlight_files(
        [str(train_path), str(test_path)],
        zero_based=False,
    )

    return X_train.toarray(), X_test.toarray(), y_train, y_test


def add_noise_features(X_train, X_test, n_noise, seed):
    """Add independent Gaussian noise features."""

    train_rng = np.random.default_rng(
        np.random.SeedSequence([seed, 1])
    )

    test_rng = np.random.default_rng(
        np.random.SeedSequence([seed, 2])
    )

    train_noise = train_rng.normal(
        loc=0.0,
        scale=1.0,
        size=(n_noise, X_train.shape[0]),
    ).T

    test_noise = test_rng.normal(
        loc=0.0,
        scale=1.0,
        size=(n_noise, X_test.shape[0]),
    ).T

    X_train_modified = np.hstack((X_train, train_noise))
    X_test_modified = np.hstack((X_test, test_noise))

    return X_train_modified, X_test_modified


def save_data(
    X_train,
    X_test,
    y_train,
    y_test,
    directory,
    dataset,
    scenario,
    seed,
):
    """Save modified data in a separate scenario directory."""

    output_dir = (
        directory / "robustness" / scenario / f"seed_{seed}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    dump_svmlight_file(
        X_train,
        y_train,
        str(output_dir / f"{dataset}.train"),
        zero_based=False,
    )

    dump_svmlight_file(
        X_test,
        y_test,
        str(output_dir / f"{dataset}.test"),
        zero_based=False,
    )

    return output_dir


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prepare datasets for robustness experiments"
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )

    parser.add_argument(
        "--dataset",
        choices=["california_housing"],
        required=True,
    )

    parser.add_argument(
        "--experiment",
        choices=["noise_features"],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--n_noise",
        type=int,
        choices=[4, 8, 16],
        default=8,
    )

    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_original_data(
        args.directory,
        args.dataset,
        args.seed,
    )

    print("Original training shape:", X_train.shape)
    print("Original test shape:", X_test.shape)

    if args.experiment == "noise_features":

        X_train_modified, X_test_modified = add_noise_features(
            X_train,
            X_test,
            args.n_noise,
            args.seed,
        )

        scenario = f"noise_features_{args.n_noise}"

    output_dir = save_data(
        X_train_modified,
        X_test_modified,
        y_train,
        y_test,
        args.directory,
        args.dataset,
        scenario,
        args.seed,
    )

    print("Modified training shape:", X_train_modified.shape)
    print("Modified test shape:", X_test_modified.shape)
    print("Experiment:", scenario)
    print("Seed:", args.seed)
    print("Dataset saved to:", output_dir)
