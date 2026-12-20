# AI assistance (ChatGPT):
# Assisted with adaptive feature ranking and selection under robustness
# scenarios.
# See the AI declaration in the report appendix.

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file, dump_svmlight_file

from get_book_baseline_robustness_dataset import (
    DATASET,
    SEEDS,
    SCENARIOS,
)

from select_book_baseline_features import (
    FEATURE_NAMES,
    DATA_SUFFIXES,
    rank_features,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "book_baseline" / "robustness"
MODELS = ROOT / "models" / "book_baseline" / "robustness"

N_SELECTED_FEATURES = 6
REFERENCE_TREES = 128


def get_feature_names(n_features):
    """Return original and artificial feature names."""

    n_noise = n_features - len(FEATURE_NAMES)

    if n_noise < 0:
        raise ValueError("Invalid number of input features")

    return FEATURE_NAMES + [
        f"Noise_{i + 1}"
        for i in range(n_noise)
    ]


def load_feature_importance(model_path, log_path, n_features):
    """Extract gain importance from a robustness reference model."""

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    log_text = log_path.read_text(encoding="utf-8")

    if "Finished training" not in log_text:
        raise ValueError("Reference training did not finish")

    model = lgb.Booster(model_file=str(model_path))

    # Account for the unused LIBSVM feature column.
    if model.num_feature() != n_features + 1:
        raise ValueError(
            f"Unexpected model feature count: {model.num_feature()}"
        )

    actual_trees = model.num_trees()

    if not 1 <= actual_trees <= REFERENCE_TREES:
        raise ValueError("Unexpected reference tree count")

    # Allow fewer trees only if no valid splits remain.
    if actual_trees < REFERENCE_TREES:
        if "Stopped training because there are no more leaves" not in log_text:
            raise ValueError("Unexpected reduction in reference trees")

    gain = model.feature_importance(
        importance_type="gain"
    )

    if gain[0] != 0:
        raise ValueError("Unused feature has non-zero importance")

    # Recover the original feature indexing.
    gain = gain[1:]

    if not np.isfinite(gain).all():
        raise ValueError("Non-finite feature importance")

    if np.any(gain < 0) or gain.sum() <= 0:
        raise ValueError("Invalid feature importance")

    return gain, actual_trees


def save_feature_subset(
    input_dir,
    selected_indices,
    ranked_indices,
    gain,
    feature_names,
    scenario,
    seed,
    actual_trees,
):
    """Save datasets containing the six selected features."""

    output_dir = input_dir / f"features_{N_SELECTED_FEATURES}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Apply the same feature selection to every dataset.
    for suffix in DATA_SUFFIXES:

        input_path = input_dir / f"{DATASET}.{suffix}"
        output_path = output_dir / f"{DATASET}.{suffix}"

        X, y = load_svmlight_file(
            str(input_path),
            zero_based=False,
            n_features=len(feature_names),
        )

        X = X.toarray()

        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite features: {suffix}")

        if not np.isfinite(y).all():
            raise ValueError(f"Non-finite targets: {suffix}")

        X_selected = X[:, selected_indices]

        if X_selected.shape != (len(y), N_SELECTED_FEATURES):
            raise ValueError(f"Unexpected dataset shape: {suffix}")

        dump_svmlight_file(
            X_selected,
            y,
            str(output_path),
            zero_based=False,
        )

        print(f"{suffix}: {X.shape} -> {X_selected.shape}")

    # Store feature selection metadata for reproducibility.
    metadata = {
        "dataset": DATASET,
        "scenario": scenario,
        "seed": seed,
        "importance_type": "gain",
        "n_input_features": len(feature_names),
        "n_selected_features": N_SELECTED_FEATURES,
        "reference_actual_trees": actual_trees,
        "selected_feature_indices": selected_indices.tolist(),
        "selected_feature_names": [
            feature_names[index]
            for index in selected_indices
        ],
        "n_selected_noise_features": int(
            np.sum(selected_indices >= len(FEATURE_NAMES))
        ),
        "retained_gain_share": float(
            gain[selected_indices].sum() / gain.sum()
        ),
        "feature_ranking": [
            {
                "rank": rank,
                "original_index": int(index),
                "feature_name": feature_names[index],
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

    print(
        f"Retained gain share: "
        f"{100 * metadata['retained_gain_share']:.4f}%"
    )

    print(
        f"Selected noise features: "
        f"{metadata['n_selected_noise_features']}"
    )

    print(f"Dataset saved to: {output_dir}")


def main():

    parser = argparse.ArgumentParser(
        description="Select features for book-based robustness experiments"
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
        default=42,
    )

    args = parser.parse_args()

    n_features, _ = SCENARIOS[args.scenario]

    feature_names = get_feature_names(n_features)

    input_dir = (
        DATA
        / args.scenario
        / f"seed_{args.seed}"
    )

    model_dir = (
        MODELS
        / args.scenario
        / f"seed_{args.seed}"
        / "feature_ranking"
    )

    gain, actual_trees = load_feature_importance(
        model_dir / "reference.txt",
        model_dir / "reference.out",
        n_features,
    )

    ranked_indices = rank_features(gain)

    print(f"Scenario: {args.scenario}")
    print(f"Seed: {args.seed}")
    print(f"Reference trees: {actual_trees}")
    print(f"Input features: {n_features}")

    # Select the six highest-ranked features.
    # Preserve their original relative order.
    selected_indices = np.sort(
        ranked_indices[:N_SELECTED_FEATURES]
    )

    save_feature_subset(
        input_dir,
        selected_indices,
        ranked_indices,
        gain,
        feature_names,
        args.scenario,
        args.seed,
        actual_trees,
    )

    print("Feature selection completed successfully")


if __name__ == "__main__":
    main()
