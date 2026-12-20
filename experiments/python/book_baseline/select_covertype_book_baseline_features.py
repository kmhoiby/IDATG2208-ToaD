# AI assistance (ChatGPT):
# Assisted with feature ranking and construction of selected feature
# subsets.
# See the AI declaration in the report appendix.

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file, dump_svmlight_file


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "book_baseline" / "covtype"
MODELS = ROOT / "models" / "book_baseline"

DATASET = "covtype"
SEEDS = [42, 43, 44, 45, 46]
FEATURE_COUNTS = [8, 16, 32]

FEATURE_NAMES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
] + [
    f"Wilderness_Area_{i}" for i in range(1, 5)
] + [
    f"Soil_Type_{i}" for i in range(1, 41)
]

DATA_SUFFIXES = [
    "train",
    "valid",
    "full_train",
    "test",
]


def load_feature_importance(model_path):
    """Extract gain importance from the reference model."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Reference model not found: {model_path}"
        )

    model = lgb.Booster(model_file=str(model_path))

    # Verify the expected number of features and trees.
    if model.num_feature() != len(FEATURE_NAMES) + 1:
        raise ValueError(
            f"Unexpected model feature count: {model.num_feature()}"
        )

    if model.num_trees() != 128:
        raise ValueError(
            f"Unexpected reference tree count: {model.num_trees()}"
        )

    # Extract gain importance, including the unused column.
    gain = model.feature_importance(
        importance_type="gain"
    )

    # Verify that the unused LIBSVM column has no importance.
    if gain[0] != 0:
        raise ValueError(
            "The unused feature column has non-zero importance"
        )

    # Remove the unused column to recover the original indexing.
    gain = gain[1:]

    if not np.isfinite(gain).all():
        raise ValueError("Feature importance contains non-finite values")

    if np.any(gain < 0) or gain.sum() <= 0:
        raise ValueError("Invalid feature importance values")

    return gain


def rank_features(gain):
    """Rank features by descending gain importance."""

    # Resolve equal gain values using the original feature index.
    ranked_indices = np.argsort(
        -gain,
        kind="stable",
    )

    return ranked_indices


def load_dataset(path):
    """Load a dataset using the original feature indexing."""

    X, y = load_svmlight_file(
        str(path),
        zero_based=False,
        n_features=len(FEATURE_NAMES),
    )

    return X.toarray(), y


def save_feature_subset(
    input_dir,
    selected_indices,
    ranked_indices,
    gain,
    seed,
):
    """Save datasets containing only the selected features."""

    n_features = len(selected_indices)

    output_dir = input_dir / f"features_{n_features}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Apply the same feature selection to every dataset.
    for suffix in DATA_SUFFIXES:

        input_path = input_dir / f"{DATASET}.{suffix}"
        output_path = output_dir / f"{DATASET}.{suffix}"

        X, y = load_dataset(input_path)

        X_selected = X[:, selected_indices]

        if X_selected.shape != (len(y), n_features):
            raise ValueError(
                f"Unexpected selected dataset shape: {suffix}"
            )

        dump_svmlight_file(
            X_selected,
            y,
            str(output_path),
            zero_based=False,
        )

        print(
            f"{suffix}: {X.shape} -> {X_selected.shape}"
        )

    # Store the original feature mapping and gain values.
    metadata = {
        "dataset": DATASET,
        "seed": seed,
        "importance_type": "gain",
        "n_selected_features": n_features,
        "selected_feature_indices": selected_indices.tolist(),
        "selected_feature_names": [
            FEATURE_NAMES[index]
            for index in selected_indices
        ],
        "feature_ranking": [
            {
                "rank": rank,
                "original_index": int(index),
                "feature_name": FEATURE_NAMES[index],
                "gain": float(gain[index]),
                "gain_share": float(gain[index] / gain.sum()),
            }
            for rank, index in enumerate(
                ranked_indices,
                start=1,
            )
        ],
    }

    metadata_path = output_dir / "selected_features.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(
        "Selected features:",
        ", ".join(metadata["selected_feature_names"]),
    )

    print(f"Dataset saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Select features for the book-based baseline"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42,
    )

    args = parser.parse_args()

    input_dir = DATA / f"seed_{args.seed}"

    model_path = (
    MODELS
    / "covtype"
    / f"seed_{args.seed}"
    / "feature_ranking"
    / "reference.txt"
)

    gain = load_feature_importance(model_path)
    ranked_indices = rank_features(gain)

    print(f"Feature ranking for seed {args.seed}:")

    for rank, index in enumerate(ranked_indices, start=1):

        gain_share = 100 * gain[index] / gain.sum()

        print(
            f"{rank}. {FEATURE_NAMES[index]}: "
            f"gain={gain[index]:.6f}, "
            f"share={gain_share:.2f}%"
        )

    # Create nested subsets containing 8, 16, and 32 features.
    for n_features in FEATURE_COUNTS:

        # Preserve the original relative feature order.
        selected_indices = np.sort(
            ranked_indices[:n_features]
        )

        print(f"\nPreparing {n_features}-feature datasets")

        save_feature_subset(
            input_dir,
            selected_indices,
            ranked_indices,
            gain,
            args.seed,
        )

    print("\nFeature selection completed successfully")


if __name__ == "__main__":
    main()
