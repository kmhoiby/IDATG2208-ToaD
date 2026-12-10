
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_files


# Define the dataset location and experiment settings.
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "experiments" / "data"

DATASET = "california_housing"
SEED = 42
TRAIN_LEVELS = [10, 25, 50]


def load_data(directory):
    """Load training and test features and labels."""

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


# Load the original dataset for the selected seed.
X_train, X_test, y_train, y_test = load_data(
    DATA / f"seed_{SEED}"
)

n_samples = len(y_train)

# Reconstruct the deterministic sample selection.
rng = np.random.default_rng(
    np.random.SeedSequence([SEED, 5])
)

indices = rng.permutation(n_samples)

# Store selected indices for the nested subset checks.
selected_indices = {}


for train_pct in TRAIN_LEVELS:

    print(f"\nChecking {train_pct}% training subset")

    # Locate the generated subset dataset.
    directory = (
        DATA
        / "robustness"
        / f"training_subset_{train_pct}"
        / f"seed_{SEED}"
    )

    (
        X_train_modified,
        X_test_modified,
        y_train_modified,
        y_test_modified,
    ) = load_data(directory)

    # Calculate the expected number of retained samples.
    expected_samples = int(
        n_samples * train_pct / 100
    )

    print("Expected training samples:", expected_samples)
    print("Actual training samples:", len(y_train_modified))

    # Verify the training and test dataset dimensions.
    assert X_train_modified.shape == (
        expected_samples,
        X_train.shape[1],
    )

    assert y_train_modified.shape == (
        expected_samples,
    )

    assert X_test_modified.shape == X_test.shape
    assert y_test_modified.shape == y_test.shape

    print("Dataset dimensions: OK")

    # Verify that the complete test dataset remains unchanged.
    np.testing.assert_array_equal(
        X_test_modified,
        X_test,
    )

    np.testing.assert_array_equal(
        y_test_modified,
        y_test,
    )

    print("Test features and labels: unchanged")

    # Reconstruct the expected subset in its original order.
    subset_indices = np.sort(
        indices[:expected_samples]
    )

    # Verify that no training sample is selected more than once.
    assert len(np.unique(subset_indices)) == expected_samples

    print("Sampling without replacement: OK")

    # Verify that the original relative ordering is preserved.
    assert np.all(np.diff(subset_indices) > 0)

    # Compare generated features with the expected original rows.
    np.testing.assert_array_equal(
        X_train_modified,
        X_train[subset_indices],
    )

    # Verify that each selected sample retains its original label.
    np.testing.assert_array_equal(
        y_train_modified,
        y_train[subset_indices],
    )

    print("Training features and labels: unchanged")
    print("Expected sample selection: OK")
    print("Original relative ordering: preserved")

    # Verify that all numerical values are finite.
    assert np.isfinite(X_train_modified).all()
    assert np.isfinite(y_train_modified).all()

    print("Numerical values: OK")

    # Store the selected indices for cross-level validation.
    selected_indices[train_pct] = subset_indices

    print(f"All checks passed for {train_pct}% training subset")


# Verify that smaller subsets are contained in larger subsets.
assert np.isin(
    selected_indices[10],
    selected_indices[25],
).all()

assert np.isin(
    selected_indices[25],
    selected_indices[50],
).all()

print("\n10% subset contained in 25% subset: OK")
print("25% subset contained in 50% subset: OK")

print("\nAll training subset dataset checks passed.")
