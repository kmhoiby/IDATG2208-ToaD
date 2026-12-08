
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_files


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "data"

original_dir = DATA / "seed_42"

modified_dir = (
    DATA / "robustness" / "noise_features_8" / "seed_42"
)

dataset = "california_housing"


def load_data(directory):
    X_train, y_train, X_test, y_test = load_svmlight_files(
        [
            str(directory / f"{dataset}.train"),
            str(directory / f"{dataset}.test"),
        ],
        zero_based=False,
    )

    return X_train.toarray(), X_test.toarray(), y_train, y_test


X_train, X_test, y_train, y_test = load_data(original_dir)

X_train_mod, X_test_mod, y_train_mod, y_test_mod = load_data(
    modified_dir
)

# Verify dataset dimensions.
assert X_train_mod.shape == (16512, 16)
assert X_test_mod.shape == (4128, 16)

print("Dataset dimensions: OK")

# Verify that original features are unchanged.
np.testing.assert_array_equal(
    X_train, X_train_mod[:, :8]
)

np.testing.assert_array_equal(
    X_test, X_test_mod[:, :8]
)

print("Original features unchanged: OK")

# Verify that labels are unchanged.
np.testing.assert_array_equal(y_train, y_train_mod)
np.testing.assert_array_equal(y_test, y_test_mod)

print("Labels unchanged: OK")

# Extract the added noise features.
train_noise = X_train_mod[:, 8:]
test_noise = X_test_mod[:, 8:]

# Verify the number of noise features.
assert train_noise.shape[1] == 8
assert test_noise.shape[1] == 8

print("Number of noise features: OK")

# Check the distribution of the noise.
for name, noise in [
    ("Training", train_noise),
    ("Test", test_noise),
]:
    means = noise.mean(axis=0)
    stds = noise.std(axis=0)

    print(f"\n{name} noise features:")
    print("Mean per feature:", np.round(means, 4))
    print("Std per feature: ", np.round(stds, 4))

    assert np.all(np.abs(means) < 0.05)
    assert np.all(np.abs(stds - 1) < 0.05)

# Check that train and test noise are different.
assert not np.array_equal(
    train_noise[:len(test_noise)],
    test_noise,
)

print("\nSeparate train/test noise: OK")
print("All robustness dataset checks passed.")


# Verify consistency across noise feature scenarios.

print("\nChecking consistency across noise scenarios...")

scenarios = {}

for n_noise in [4, 8, 16]:

    scenario_dir = (
        DATA
        / "robustness"
        / f"noise_features_{n_noise}"
        / "seed_42"
    )

    X_tr, X_te, y_tr, y_te = load_data(scenario_dir)

    # Verify dimensions.
    assert X_tr.shape == (16512, 8 + n_noise)
    assert X_te.shape == (4128, 8 + n_noise)

    # Verify original features.
    np.testing.assert_array_equal(X_train, X_tr[:, :8])
    np.testing.assert_array_equal(X_test, X_te[:, :8])

    # Verify original labels.
    np.testing.assert_array_equal(y_train, y_tr)
    np.testing.assert_array_equal(y_test, y_te)

    scenarios[n_noise] = (X_tr, X_te)

    print(f"Noise features {n_noise}: OK")

# Compare the shared features across scenarios.

for smaller, larger in [(4, 8), (4, 16), (8, 16)]:

    X_tr_small, X_te_small = scenarios[smaller]
    X_tr_large, X_te_large = scenarios[larger]

    n_columns = 8 + smaller

    np.testing.assert_array_equal(
        X_tr_small,
        X_tr_large[:, :n_columns],
    )

    np.testing.assert_array_equal(
        X_te_small,
        X_te_large[:, :n_columns],
    )

    print(f"Noise {smaller} vs. {larger}: OK")

print("\nAll noise scenario checks passed.")
