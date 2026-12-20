# AI assistance (ChatGPT):
# Assisted with generation of controlled feature noise, label noise,
# training subsets and distribution shifts.
# See the AI declaration in the report appendix.


import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_files, dump_svmlight_file

# Define the geographical distribution shift settings.
LATITUDE_INDEX = 6
LATITUDE_THRESHOLD = 36.0
GEOGRAPHICAL_TRAIN_SIZE = 7000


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



def add_label_noise(y_train, noise_pct, seed, dataset):
    """Corrupt training labels according to the dataset type."""

    # Select the same samples for reproducible experiments.
    rng_indices = np.random.default_rng(
        np.random.SeedSequence([seed, 3])
    )

    n_samples = len(y_train)
    n_corrupted = int(n_samples * noise_pct / 100)

    indices = rng_indices.permutation(n_samples)
    corrupted_indices = indices[:n_corrupted]

    y_corrupted = y_train.copy()

    if dataset == "covtype":
        # Flip binary class labels (0 <-> 1).
        if not np.isin(y_train, [0, 1]).all():
            raise ValueError("Covertype labels must be binary (0 or 1).")

        y_corrupted[corrupted_indices] = (
            1 - y_corrupted[corrupted_indices]
        )

    elif dataset == "california_housing":
        # Preserve the original Gaussian label noise method.
        rng_noise = np.random.default_rng(
            np.random.SeedSequence([seed, 4])
        )

        noise_std = np.std(y_train)

        noise = rng_noise.normal(
            loc=0.0,
            scale=noise_std,
            size=n_samples,
        )

        y_corrupted[corrupted_indices] += noise[corrupted_indices]

        print("Noise standard deviation:", noise_std)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    print("Corrupted labels:", n_corrupted)

    return y_corrupted



def create_training_subset(X_train, y_train, train_pct, seed):
    """Create a reproducible subset of the original training data."""

    # Use a separate random generator for training subset selection.
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 5])
    )

    # Calculate the number of training samples to retain.
    # Round down to the nearest integer.
    n_samples = len(y_train)

    n_subset = int(
        n_samples * train_pct / 100
    )

    # Generate a deterministic random ordering of training samples.
    # Smaller subsets are nested within larger subsets.
    indices = rng.permutation(n_samples)

    # Select the requested proportion of training samples.
    subset_indices = indices[:n_subset]

    # Preserve the original relative ordering of selected samples.
    subset_indices = np.sort(subset_indices)

    # Select matching features and labels using the same indices.
    X_subset = X_train[subset_indices]
    y_subset = y_train[subset_indices]

    # Report the subset parameters for verification.
    print("Original training samples:", n_samples)
    print("Retained training samples:", n_subset)
    print("Removed training samples:", n_samples - n_subset)
    print("Training percentage:", train_pct)

    return X_subset, y_subset


def create_distribution_shift(
    X_train,
    X_test,
    y_train,
    y_test,
    mode,
    seed,
):
    """Create a geographical shift or its matched control."""

    # Extract latitude from the original datasets.
    train_latitude = X_train[:, LATITUDE_INDEX]
    test_latitude = X_test[:, LATITUDE_INDEX]

    # Identify the northern training region.
    north_train_indices = np.flatnonzero(
        train_latitude >= LATITUDE_THRESHOLD
    )

    # Identify the southern test region.
    south_test_indices = np.flatnonzero(
        test_latitude < LATITUDE_THRESHOLD
    )

    # Select the eligible training observations.
    if mode == "control":
        eligible_indices = np.arange(len(y_train))

    elif mode == "shift":
        eligible_indices = north_train_indices

    else:
        raise ValueError(
            f"Unsupported distribution shift mode: {mode}"
        )

    # Verify that enough training observations are available.
    if len(eligible_indices) < GEOGRAPHICAL_TRAIN_SIZE:
        raise ValueError(
            "Insufficient training samples for "
            f"distribution shift mode: {mode}"
        )

    # Verify that the southern test region is not empty.
    if len(south_test_indices) == 0:
        raise ValueError("The southern test region is empty")

    # Create a reproducible random number generator.
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 6])
    )

    # Sample the same number of training observations
    # without replacement in both scenarios.
    train_indices = rng.choice(
        eligible_indices,
        size=GEOGRAPHICAL_TRAIN_SIZE,
        replace=False,
    )

    # Preserve the original observation order.
    train_indices = np.sort(train_indices)

    # Construct the modified training and test datasets.
    X_train_modified = X_train[train_indices]
    y_train_modified = y_train[train_indices]

    X_test_modified = X_test[south_test_indices]
    y_test_modified = y_test[south_test_indices]

    # Count the selected observations in each training region.
    selected_latitude = X_train_modified[:, LATITUDE_INDEX]

    n_train_north = np.sum(
        selected_latitude >= LATITUDE_THRESHOLD
    )

    n_train_south = np.sum(
        selected_latitude < LATITUDE_THRESHOLD
    )

    # Display the experiment configuration.
    print("\nGeographical distribution shift:")
    print(f"Mode: {mode}")
    print(f"Latitude threshold: {LATITUDE_THRESHOLD}")
    print(f"Original training samples: {len(y_train)}")
    print(f"Eligible training samples: {len(eligible_indices)}")
    print(f"Selected training samples: {len(y_train_modified)}")
    print(f"Northern training samples: {n_train_north}")
    print(f"Southern training samples: {n_train_south}")
    print(f"Original test samples: {len(y_test)}")
    print(f"Southern test samples: {len(y_test_modified)}")

    print(
        "Training latitude range:",
        selected_latitude.min(),
        selected_latitude.max(),
    )

    print(
        "Test latitude range:",
        X_test_modified[:, LATITUDE_INDEX].min(),
        X_test_modified[:, LATITUDE_INDEX].max(),
    )

    return (
        X_train_modified,
        X_test_modified,
        y_train_modified,
        y_test_modified,
    )


def create_covtype_distribution_shift(
    X_train, X_test, y_train, y_test, mode, seed
):
    """Create a wilderness-area distribution shift for Covertype."""

    # Covertype wilderness indicators are columns 10-13.
    train_area_1 = X_train[:, 10] == 1
    test_area_3 = X_test[:, 12] == 1

    if mode == "control":
        # Sample training observations from all wilderness areas.
        eligible_indices = np.arange(len(y_train))

    elif mode == "shift":
        # Train exclusively on wilderness area 1.
        eligible_indices = np.flatnonzero(train_area_1)

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    train_size = 7000

    if len(eligible_indices) < train_size:
        raise ValueError("Not enough training observations.")

    # Use the same seed and sample size for both scenarios.
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 6])
    )

    train_indices = np.sort(
        rng.choice(eligible_indices, size=train_size, replace=False)
    )

    test_indices = np.flatnonzero(test_area_3)

    if len(test_indices) == 0:
        raise ValueError("Wilderness area 3 has no test samples.")

    X_train_modified = X_train[train_indices]
    y_train_modified = y_train[train_indices]

    X_test_modified = X_test[test_indices]
    y_test_modified = y_test[test_indices]

    print("Covertype distribution shift")
    print("Mode:", mode)
    print("Training samples:", len(y_train_modified))
    print("Test samples:", len(y_test_modified))
    print(
        "Training class distribution:",
        np.unique(y_train_modified, return_counts=True)
    )
    print(
        "Test class distribution:",
        np.unique(y_test_modified, return_counts=True)
    )

    return (
        X_train_modified,
        X_test_modified,
        y_train_modified,
        y_test_modified,
    )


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
        default=Path(__file__).resolve().parents[2] / "data",
    )

    parser.add_argument(
        "--dataset",
        choices=["california_housing", "covtype"],
        required=True,
    )

    parser.add_argument(
        "--experiment",
        choices=[
            "noise_features",
            "label_noise",
            "training_subset",
            "distribution_shift",
        ],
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

    parser.add_argument(
        "--noise_pct",
        type=int,
        choices=[10, 20],
        default=10,
    )

    # Define the percentage of original training samples to retain.
    parser.add_argument(
        "--train_pct",
        type=int,
        choices=[10, 25, 50],
        default=50,
    )

    # Select the geographical experiment scenario.
    parser.add_argument(
        "--shift_mode",
        type=str,
        choices=["control", "shift"],
        default="shift",
        help="Geographical distribution shift scenario",
    )

    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_original_data(
        args.directory,
        args.dataset,
        args.seed,
    )

    print("Original training shape:", X_train.shape)
    print("Original test shape:", X_test.shape)


    # Use the original data as the default for all experiments.
    # Each experiment modifies only the relevant variables.
    X_train_modified = X_train
    X_test_modified = X_test
    y_train_modified = y_train
    y_test_modified = y_test

    if args.experiment == "noise_features":

        # Add independent Gaussian noise features to both datasets.
        # The original target values remain unchanged.
        X_train_modified, X_test_modified = add_noise_features(
            X_train,
            X_test,
            args.n_noise,
            args.seed,
        )

        scenario = f"noise_features_{args.n_noise}"

    elif args.experiment == "label_noise":

        # Corrupt a subset of the training labels.
        # Training features and all test data remain unchanged.
        y_train_modified = add_label_noise(
            y_train,
            args.noise_pct,
            args.seed,
            args.dataset,
        )

        scenario = f"label_noise_{args.noise_pct}"

    elif args.experiment == "training_subset":

        # Retain a reproducible subset of the training samples.
        # The original test features and labels remain unchanged.
        X_train_modified, y_train_modified = create_training_subset(
            X_train,
            y_train,
            args.train_pct,
            args.seed,
        )

        scenario = f"training_subset_{args.train_pct}"


    elif args.experiment == "distribution_shift":

        # Select the distribution shift method for each dataset.
        if args.dataset == "covtype":
            shift_function = create_covtype_distribution_shift
        else:
            shift_function = create_distribution_shift

        (
            X_train_modified,
            X_test_modified,
            y_train_modified,
            y_test_modified,
        ) = shift_function(
            X_train,
            X_test,
            y_train,
            y_test,
            args.shift_mode,
            args.seed,
        )

        scenario = f"distribution_shift_{args.shift_mode}"


    # Save the modified dataset in a separate scenario directory
    # to avoid overwriting the original training and test data.
    output_dir = save_data(
        X_train_modified,
        X_test_modified,
        y_train_modified,
        y_test_modified,
        args.directory,
        args.dataset,
        scenario,
        args.seed,
    )

    # Report dataset dimensions and experiment information.
    print("Modified training shape:", X_train_modified.shape)
    print("Modified test shape:", X_test_modified.shape)
    print("Experiment:", scenario)
    print("Seed:", args.seed)
    print("Dataset saved to:", output_dir)
