
from pathlib import Path

import numpy as np
import sys
from sklearn.datasets import load_svmlight_files


# Define the dataset location and experiment settings.
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "experiments" / "data"

DATASET = "california_housing"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

LATITUDE_INDEX = 6
LATITUDE_THRESHOLD = 36.0
TRAIN_SIZE = 7000


def load_data(directory):
    """Load the training and test datasets."""

    train_path = directory / f"{DATASET}.train"
    test_path = directory / f"{DATASET}.test"

    X_train, y_train, X_test, y_test = load_svmlight_files(
        [str(train_path), str(test_path)],
        zero_based=False,
    )

    return (
        X_train.toarray(),
        X_test.toarray(),
        y_train,
        y_test,
    )


# Load the original dataset.
X_train, X_test, y_train, y_test = load_data(
    DATA_DIR / f"seed_{SEED}"
)

# Identify the expected geographical regions.
north_train_indices = np.flatnonzero(
    X_train[:, LATITUDE_INDEX] >= LATITUDE_THRESHOLD
)

south_test_indices = np.flatnonzero(
    X_test[:, LATITUDE_INDEX] < LATITUDE_THRESHOLD
)

# Store the generated datasets for direct comparison.
datasets = {}


for mode in ["control", "shift"]:

    print(f"\nValidating distribution shift mode: {mode}")

    # Load the generated dataset.
    directory = (
        DATA_DIR
        / "robustness"
        / f"distribution_shift_{mode}"
        / f"seed_{SEED}"
    )

    X_train_modified, X_test_modified, \
        y_train_modified, y_test_modified = load_data(
            directory
        )

    # Verify the expected dataset dimensions.
    assert X_train_modified.shape == (TRAIN_SIZE, 8)

    assert X_test_modified.shape == (
        len(south_test_indices),
        8,
    )

    assert len(y_train_modified) == TRAIN_SIZE
    assert len(y_test_modified) == len(south_test_indices)

    print("Dataset dimensions: OK")

    # Reconstruct the expected training sample selection.
    if mode == "control":
        eligible_indices = np.arange(len(y_train))
    else:
        eligible_indices = north_train_indices

    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, 6])
    )

    expected_indices = np.sort(
        rng.choice(
            eligible_indices,
            size=TRAIN_SIZE,
            replace=False,
        )
    )

    # Verify sampling without replacement.
    assert len(np.unique(expected_indices)) == TRAIN_SIZE

    # Verify that the original observation order is preserved.
    assert np.all(np.diff(expected_indices) > 0)

    print("Sampling without replacement: OK")
    print("Original observation order: OK")

    # Verify that the selected features and targets are unchanged.
    np.testing.assert_array_equal(
        X_train_modified,
        X_train[expected_indices],
    )

    np.testing.assert_array_equal(
        y_train_modified,
        y_train[expected_indices],
    )

    print("Training features and targets: OK")

    # Verify that the test set contains the expected southern samples.
    np.testing.assert_array_equal(
        X_test_modified,
        X_test[south_test_indices],
    )

    np.testing.assert_array_equal(
        y_test_modified,
        y_test[south_test_indices],
    )

    print("Test features and targets: OK")

    # Verify the geographical restrictions.
    train_latitude = X_train_modified[:, LATITUDE_INDEX]
    test_latitude = X_test_modified[:, LATITUDE_INDEX]

    assert np.all(test_latitude < LATITUDE_THRESHOLD)

    if mode == "shift":
        assert np.all(train_latitude >= LATITUDE_THRESHOLD)

    else:
        assert np.any(train_latitude >= LATITUDE_THRESHOLD)
        assert np.any(train_latitude < LATITUDE_THRESHOLD)

    print("Geographical restrictions: OK")

    # Verify that all values are finite.
    for values in [
        X_train_modified,
        X_test_modified,
        y_train_modified,
        y_test_modified,
    ]:
        assert np.isfinite(values).all()

    print("Numerical values: OK")

    # Display the actual regional sample counts.
    print(
        "Northern training samples:",
        np.sum(train_latitude >= LATITUDE_THRESHOLD),
    )

    print(
        "Southern training samples:",
        np.sum(train_latitude < LATITUDE_THRESHOLD),
    )

    print("Test samples:", len(y_test_modified))

    datasets[mode] = {
        "X_train": X_train_modified,
        "X_test": X_test_modified,
        "y_train": y_train_modified,
        "y_test": y_test_modified,
    }


# Verify that both scenarios use identical test observations.
np.testing.assert_array_equal(
    datasets["control"]["X_test"],
    datasets["shift"]["X_test"],
)

np.testing.assert_array_equal(
    datasets["control"]["y_test"],
    datasets["shift"]["y_test"],
)

print("\nControl and shift test features: identical")
print("Control and shift test targets: identical")

# Verify that both scenarios have the same training size.
assert (
    len(datasets["control"]["y_train"])
    == len(datasets["shift"]["y_train"])
    == TRAIN_SIZE
)

print("Matched training sample counts: OK")

print("\nAll distribution shift dataset checks passed.")
