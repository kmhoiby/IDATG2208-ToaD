
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file, dump_svmlight_file

from get_covertype_book_baseline_robustness_dataset import (
    SCENARIOS,
    SEEDS,
)

from select_covertype_book_baseline_features import (
    FEATURE_NAMES,
    DATA_SUFFIXES,
    rank_features,
)


# Project directories.
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "book_baseline" / "robustness"
MODELS = ROOT / "models" / "book_baseline" / "robustness"

DATASET = "covtype"

# Selected feature counts from the original Task B experiment.
FEATURE_COUNTS = [8, 32]

# Reference model settings for gain-based feature ranking.
REFERENCE_TREES = 128
REFERENCE_DEPTH = 4
LEARNING_RATE = 0.1


def get_feature_names(scenario):
    """Return original Covertype features and any added noise features."""

    n_features = SCENARIOS[scenario]
    n_noise = n_features - len(FEATURE_NAMES)

    if n_noise < 0:
        raise ValueError("Invalid number of input features.")

    noise_names = [
        f"Noise_{i + 1}"
        for i in range(n_noise)
    ]

    feature_names = FEATURE_NAMES + noise_names

    if len(feature_names) != n_features:
        raise ValueError("Incorrect feature count.")

    return feature_names


def load_feature_importance(scenario, seed):
    """Load gain-based feature importance from a reference model."""

    model_path = (
        MODELS
        / scenario
        / f"seed_{seed}"
        / "feature_ranking"
        / "reference.txt"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    booster = lgb.Booster(model_file=str(model_path))

    n_features = SCENARIOS[scenario]

    # Account for the unused LIBSVM column at index zero.
    if booster.num_feature() != n_features + 1:
        raise ValueError("Unexpected number of model features.")

    if booster.num_trees() != REFERENCE_TREES:
        raise ValueError("Unexpected number of trees.")

    gain = booster.feature_importance(
        importance_type="gain"
    )

    if gain[0] != 0:
        raise ValueError("Unused feature has non-zero importance.")

    # Remove the unused LIBSVM column.
    gain = gain[1:]

    if not np.isfinite(gain).all():
        raise ValueError("Invalid feature importance values.")

    if np.any(gain < 0) or gain.sum() <= 0:
        raise ValueError("Invalid feature importance.")

    return gain


def save_feature_subsets(scenario, seed, gain):
    """Select important features and save robustness datasets."""

    input_dir = DATA / scenario / f"seed_{seed}"
    feature_names = get_feature_names(scenario)
    ranked_indices = rank_features(gain)

    for n_selected in FEATURE_COUNTS:
        # Keep the selected features in their original order.
        selected_indices = np.sort(
            ranked_indices[:n_selected]
        )

        output_dir = input_dir / f"features_{n_selected}"
        output_dir.mkdir(parents=True, exist_ok=True)

        for suffix in DATA_SUFFIXES:
            input_path = input_dir / f"{DATASET}.{suffix}"
            output_path = output_dir / f"{DATASET}.{suffix}"

            X, y = load_svmlight_file(
                str(input_path),
                zero_based=False,
                n_features=len(feature_names),
            )

            X_selected = X[:, selected_indices]

            dump_svmlight_file(
                X_selected,
                y,
                str(output_path),
                zero_based=False,
            )

            print(
                f"{suffix}: {X.shape} -> {X_selected.shape}"
            )

        metadata = {
            "dataset": DATASET,
            "scenario": scenario,
            "seed": seed,
            "importance_type": "gain",
            "n_input_features": len(feature_names),
            "n_selected_features": n_selected,
            "selected_feature_indices": selected_indices.tolist(),
            "selected_feature_names": [
                feature_names[index]
                for index in selected_indices
            ],
            "n_selected_noise_features": int(sum(
                 index >= len(FEATURE_NAMES)
                for index in selected_indices
            )),
        }

        with (output_dir / "selected_features.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(metadata, file, indent=4)

        print(f"Saved {n_selected} features to: {output_dir}")


def main():
    """Select features for one Covertype robustness experiment."""

    parser = argparse.ArgumentParser(
        description="Select features for Covertype book baseline robustness"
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
        required=True,
    )

    args = parser.parse_args()

    gain = load_feature_importance(
        args.scenario,
        args.seed,
    )

    save_feature_subsets(
        args.scenario,
        args.seed,
        gain,
    )

    print("\nFeature selection completed successfully.")


if __name__ == "__main__":
    main()
