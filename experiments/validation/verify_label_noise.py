
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_files


# Define the dataset location and experiment parameters.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "data"

DATASET = "california_housing"
SEED = 42
NOISE_LEVELS = [10, 20]


def load_data(directory):
    """Load training and test data from a dataset directory."""

    train_path = directory / f"{DATASET}.train"
    test_path = directory / f"{DATASET}.test"

    # Preserve the original one-based LIBSVM feature indexing.
    X_train, y_train, X_test, y_test = load_svmlight_files(
        [str(train_path), str(test_path)],
        zero_based=False,
    )

    return X_train.toarray(), X_test.toarray(), y_train, y_test


# Load the original dataset as the clean reference.
X_train, X_test, y_train, y_test = load_data(
    DATA / f"seed_{SEED}"
)

# Store corruption masks and modified labels for nested-level checks.
corruption_masks = {}
modified_labels = {}

for noise_pct in NOISE_LEVELS:

    print(f"\nChecking {noise_pct}% label noise")

    # Load the modified dataset for the current noise level.
    directory = (
        DATA
        / "robustness"
        / f"label_noise_{noise_pct}"
        / f"seed_{SEED}"
    )

    X_train_modified, X_test_modified, \
        y_train_modified, y_test_modified = load_data(directory)

    # Verify that dataset dimensions remain unchanged.
    assert X_train_modified.shape == X_train.shape
    assert X_test_modified.shape == X_test.shape
    assert y_train_modified.shape == y_train.shape
    assert y_test_modified.shape == y_test.shape

    print("Dataset dimensions: OK")

    # Verify that training and test features are unchanged.
    np.testing.assert_array_equal(
        X_train_modified, X_train
    )

    np.testing.assert_array_equal(
        X_test_modified, X_test
    )

    print("Training and test features: unchanged")

    # Verify that test labels remain unchanged.
    np.testing.assert_array_equal(
        y_test_modified, y_test
    )

    print("Test labels: unchanged")

    # Identify training labels that differ from the clean reference.
    corruption_mask = y_train_modified != y_train

    n_corrupted = np.count_nonzero(corruption_mask)

    expected_corrupted = int(
        len(y_train) * noise_pct / 100
    )

    assert n_corrupted == expected_corrupted

    print("Expected corrupted labels:", expected_corrupted)
    print("Actual corrupted labels:", n_corrupted)

    # Verify that all modified labels contain finite values.
    assert np.isfinite(y_train_modified).all()

    print("Numerical values: OK")

    # Extract the noise applied to the selected training labels.
    noise = (
        y_train_modified[corruption_mask]
        - y_train[corruption_mask]
    )

    expected_std = np.std(y_train)
    observed_mean = np.mean(noise)
    observed_std = np.std(noise)

    print("Expected noise mean:", 0.0)
    print("Observed noise mean:", observed_mean)

    print("Expected noise standard deviation:", expected_std)
    print("Observed noise standard deviation:", observed_std)

    # Check that the observed noise statistics are reasonably
    # close to the intended Gaussian distribution parameters.
    assert abs(observed_mean) < 0.1 * expected_std

    assert abs(observed_std - expected_std) < 0.1 * expected_std

    print("Noise statistics: OK")

    # Store the results for comparison between noise levels.
    corruption_masks[noise_pct] = corruption_mask
    modified_labels[noise_pct] = y_train_modified

    print(f"All checks passed for {noise_pct}% label noise")


# Verify that all labels corrupted at 10% are also corrupted at 20%.
mask_10 = corruption_masks[10]
mask_20 = corruption_masks[20]

assert np.all(mask_20[mask_10])

print("\nNested corruption masks: OK")

# Verify that overlapping samples receive identical noise values.
np.testing.assert_array_equal(
    modified_labels[10][mask_10],
    modified_labels[20][mask_10],
)

print("Identical noise for overlapping samples: OK")

print("\nAll label noise dataset checks passed.")
