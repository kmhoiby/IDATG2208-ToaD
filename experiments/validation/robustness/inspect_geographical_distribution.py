
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_files


# Define the dataset location and experiment settings.
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "experiments" / "data"

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]

LATITUDE_INDEX = 6
LONGITUDE_INDEX = 7

LATITUDE_THRESHOLDS = [34, 35, 36, 37, 38]

rows = []


for seed in SEEDS:

    # Load the original training and test datasets.
    seed_dir = DATA_DIR / f"seed_{seed}"

    train_path = seed_dir / f"{DATASET}.train"
    test_path = seed_dir / f"{DATASET}.test"

    X_train, y_train, X_test, y_test = load_svmlight_files(
        [str(train_path), str(test_path)],
        zero_based=False,
    )

    X_train = X_train.toarray()
    X_test = X_test.toarray()

    # Verify the expected number of input features.
    assert X_train.shape[1] == 8
    assert X_test.shape[1] == 8

    # Extract geographical coordinates.
    train_latitude = X_train[:, LATITUDE_INDEX]
    test_latitude = X_test[:, LATITUDE_INDEX]

    train_longitude = X_train[:, LONGITUDE_INDEX]
    test_longitude = X_test[:, LONGITUDE_INDEX]

    # Display the geographical ranges.
    print(f"\nSeed: {seed}")
    print(f"Training samples: {len(y_train)}")
    print(f"Test samples: {len(y_test)}")

    print(
        "Latitude range:",
        train_latitude.min(),
        train_latitude.max(),
    )

    print(
        "Longitude range:",
        train_longitude.min(),
        train_longitude.max(),
    )

    # Evaluate different geographical boundaries.
    for threshold in LATITUDE_THRESHOLDS:

        train_north = train_latitude >= threshold
        train_south = train_latitude < threshold

        test_north = test_latitude >= threshold
        test_south = test_latitude < threshold

        # Verify that every observation belongs to one region.
        assert train_north.sum() + train_south.sum() == len(y_train)
        assert test_north.sum() + test_south.sum() == len(y_test)

        rows.append({
            "seed": seed,
            "latitude_threshold": threshold,
            "train_north": int(train_north.sum()),
            "train_south": int(train_south.sum()),
            "test_north": int(test_north.sum()),
            "test_south": int(test_south.sum()),
            "train_north_pct": 100 * train_north.mean(),
            "train_south_pct": 100 * train_south.mean(),
        })

        # Display target statistics for the proposed boundary.
        if threshold == 36:

            print("\nTarget statistics at latitude 36:")

            for region, mask in [
                ("North", train_north),
                ("South", train_south),
            ]:

                targets = y_train[mask]

                print(
                    f"{region}: "
                    f"n={len(targets)}, "
                    f"mean={np.mean(targets):.4f}, "
                    f"std={np.std(targets):.4f}"
                )


# Combine the geographical statistics across all seeds.
results = pd.DataFrame(rows)

print("\nGeographical distribution by seed:")

print(
    results.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)

# Calculate the average regional sample counts.
summary = (
    results.groupby("latitude_threshold")
    .agg(
        train_north=("train_north", "mean"),
        train_south=("train_south", "mean"),
        test_north=("test_north", "mean"),
        test_south=("test_south", "mean"),
        train_north_pct=("train_north_pct", "mean"),
        train_south_pct=("train_south_pct", "mean"),
    )
)

print("\nAverage geographical distribution across five seeds:")

print(
    summary.to_string(
        float_format=lambda value: f"{value:.2f}",
    )
)

print("\nGeographical distribution inspection completed.")
