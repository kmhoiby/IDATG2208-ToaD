# AI assistance (ChatGPT):
# Assisted with validation of selected features and feature subset
# consistency.
# See the AI declaration in the report appendix.

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file


ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "experiments" / "data" / "book_baseline"
MODELS = ROOT / "experiments" / "models" / "book_baseline"

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]
FEATURE_COUNTS = [4, 6, 8]

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

DATA_SUFFIXES = [
    "train",
    "valid",
    "full_train",
    "test",
]


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def load_data(path, n_features):
    """Load a dataset with the expected number of features."""

    X, y = load_svmlight_file(
        str(path),
        zero_based=False,
        n_features=n_features,
    )

    return X.toarray(), y


def verify_seed(seed):
    """Validate feature selection for one seed."""

    input_dir = DATA / f"seed_{seed}"

    model_path = (
        MODELS
        / f"seed_{seed}"
        / "feature_ranking"
        / "reference.txt"
    )

    # Independently extract gain importance.
    model = lgb.Booster(model_file=str(model_path))

    require(
        model.num_feature() == 9,
        "Unexpected reference model feature count",
    )

    require(
        model.num_trees() == 128,
        "Unexpected reference model tree count",
    )

    gain = model.feature_importance(
        importance_type="gain"
    )

    require(
        gain[0] == 0,
        "Unused feature has non-zero importance",
    )

    gain = gain[1:]

    require(
        np.isfinite(gain).all()
        and np.all(gain >= 0)
        and gain.sum() > 0,
        "Invalid gain importance values",
    )

    # Independently rank features by gain and original index.
    expected_ranking = sorted(
        range(len(FEATURE_NAMES)),
        key=lambda index: (-gain[index], index),
    )

    previous_subset = set()

    for n_features in FEATURE_COUNTS:

        print(f"\nValidating {n_features}-feature subset")

        subset_dir = input_dir / f"features_{n_features}"

        metadata_path = (
            subset_dir / "selected_features.json"
        )

        with metadata_path.open(
            "r", encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        selected_indices = np.array(
            metadata["selected_feature_indices"]
        )

        expected_indices = np.array(
            sorted(expected_ranking[:n_features])
        )

        # Verify metadata and selected feature indices.
        require(
            metadata["dataset"] == DATASET
            and metadata["seed"] == seed
            and metadata["importance_type"] == "gain"
            and metadata["n_selected_features"] == n_features,
            "Invalid feature selection metadata",
        )

        require(
            np.array_equal(
                selected_indices,
                expected_indices,
            ),
            "Selected features do not match gain ranking",
        )

        expected_names = [
            FEATURE_NAMES[index]
            for index in expected_indices
        ]

        require(
            metadata["selected_feature_names"]
            == expected_names,
            "Feature names do not match selected indices",
        )

        print("Selected feature mapping: PASS")

        # Verify the complete stored feature ranking.
        ranking = metadata["feature_ranking"]

        require(
            len(ranking) == len(FEATURE_NAMES),
            "Incomplete feature ranking",
        )

        for rank, index in enumerate(
            expected_ranking, start=1
        ):
            entry = ranking[rank - 1]

            require(
                entry["rank"] == rank
                and entry["original_index"] == index
                and entry["feature_name"] == FEATURE_NAMES[index],
                "Incorrect feature ranking",
            )

            require(
                np.isclose(
                    entry["gain"],
                    gain[index],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "Incorrect stored gain value",
            )

            require(
                np.isclose(
                    entry["gain_share"],
                    gain[index] / gain.sum(),
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "Incorrect stored gain share",
            )

        print("Feature ranking and gain values: PASS")

        # Verify that smaller feature subsets are nested.
        current_subset = set(selected_indices.tolist())

        require(
            previous_subset.issubset(current_subset),
            "Feature subsets are not nested",
        )

        previous_subset = current_subset

        print("Nested feature subsets: PASS")

        # Compare every generated dataset with its source.
        for suffix in DATA_SUFFIXES:

            X_original, y_original = load_data(
                input_dir / f"{DATASET}.{suffix}",
                len(FEATURE_NAMES),
            )

            X_selected, y_selected = load_data(
                subset_dir / f"{DATASET}.{suffix}",
                n_features,
            )

            require(
                X_selected.shape
                == (len(y_original), n_features),
                f"Unexpected dataset shape: {suffix}",
            )

            require(
                np.array_equal(
                    X_selected,
                    X_original[:, expected_indices],
                ),
                f"Incorrect feature values: {suffix}",
            )

            require(
                np.array_equal(
                    y_selected,
                    y_original,
                ),
                f"Modified target values: {suffix}",
            )

            print(f"{suffix} features and labels: PASS")

        retained_gain = (
            100 * gain[selected_indices].sum() / gain.sum()
        )

        print("Selected features:", ", ".join(expected_names))
        print(f"Retained gain importance: {retained_gain:.2f}%")

    print(f"\nAll feature selection checks passed for seed {seed}")


def main():
    parser = argparse.ArgumentParser(
        description="Validate book-based baseline feature selection"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42,
    )

    args = parser.parse_args()

    verify_seed(args.seed)


if __name__ == "__main__":
    main()
