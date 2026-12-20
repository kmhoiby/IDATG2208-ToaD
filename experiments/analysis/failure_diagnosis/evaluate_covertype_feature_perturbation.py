# AI assistance (ChatGPT):
# Assisted with controlled feature perturbation and evaluation of
# classification model sensitivity.
# See the AI declaration in the report appendix.

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.datasets import load_svmlight_files
from sklearn.metrics import accuracy_score, roc_auc_score

from analyze_covertype_feature_concentration import (
    DATASET,
    SEEDS,
    MODEL_SIZES,
    MODEL_VARIANTS,
    FEATURE_NAMES,
    get_model_path,
)


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_RESULTS = ROOT / "analysis" / "results"
DATA = ROOT / "data"

NOISE_LEVELS = [0.1, 0.5, 1.0]


def load_data(seed):
    """Load the original training and test data."""

    directory = DATA / f"seed_{seed}"

    X_train, y_train, X_test, y_test = load_svmlight_files(
        [
            str(directory / f"{DATASET}.train"),
            str(directory / f"{DATASET}.test"),
        ],
        zero_based=True,
        n_features=55,
    )

    X_train = X_train.toarray()
    X_test = X_test.toarray()

    # Verify the unused LIBSVM feature column.
    if np.any(X_train[:, 0]) or np.any(X_test[:, 0]):
        raise ValueError("Expected an unused feature zero.")

    if len(y_train) != 464809 or len(y_test) != 116203:
        raise ValueError("Unexpected dataset size.")

    return X_train, X_test, y_test


def calculate_metrics(y_true, probabilities):
    """Calculate accuracy and ROC AUC for binary classification."""

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predictions.")

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, predictions)
    auc = roc_auc_score(y_true, probabilities)

    return accuracy, auc


def select_features(seed, tree, depth):
    """Select features using baseline gain importance."""

    path = get_model_path(
        seed, tree, depth, "LightGBM", 0, 0, 0
    )

    booster = lgb.Booster(model_file=str(path))

    gains = booster.feature_importance(
        importance_type="gain"
    )

    # Only perturb the ten continuous Covertype features.
    # Wilderness-area and soil-type indicators are binary.
    feature_indices = list(range(1, 11))

    highest = max(
        feature_indices,
        key=lambda index: gains[index],
    )

    lowest = min(
        feature_indices,
        key=lambda index: gains[index],
    )

    if highest == lowest:
        raise ValueError("Selected features must differ.")

    return {
        "high_importance": highest,
        "low_importance": lowest,
    }


def create_perturbed_data(
    X_train, X_test, seed, selected_features
):
    """Create matched test-time feature perturbations."""

    datasets = []

    for importance, index in selected_features.items():

        # Scale noise using training data statistics.
        feature_std = float(
            np.std(X_train[:, index])
        )

        if feature_std <= 0:
            raise ValueError("Invalid feature standard deviation.")

        # Reuse the same noise direction across noise levels.
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, 7, index])
        )

        standard_noise = rng.normal(
            size=len(X_test)
        )

        for level in NOISE_LEVELS:

            perturbed = X_test.copy()

            noise = (
                standard_noise * feature_std * level
            )

            perturbed[:, index] += noise

            # Verify that only the selected feature changed.
            other_features = [
                i for i in range(X_test.shape[1])
                if i != index
            ]

            if not np.array_equal(
                perturbed[:, other_features],
                X_test[:, other_features],
            ):
                raise ValueError(
                    "Unexpected changes to other features."
                )

            datasets.append({
                "importance": importance,
                "feature_index": index,
                "feature_name": FEATURE_NAMES[index],
                "noise_level": level,
                "feature_std": feature_std,
                "X": perturbed,
            })

    return datasets


def main():
    """Evaluate sensitivity to controlled feature noise."""

    results = []

    for seed in SEEDS:

        X_train, X_test, y_test = load_data(seed)

        for tree, depth in MODEL_SIZES:

            selected_features = select_features(
                seed, tree, depth
            )

            # Generate test data once for all model variants.
            perturbed_datasets = create_perturbed_data(
                X_train,
                X_test,
                seed,
                selected_features,
            )

            for model, fp, tp, ms in MODEL_VARIANTS:

                path = get_model_path(
                    seed, tree, depth, model, fp, tp, ms
                )

                booster = lgb.Booster(
                    model_file=str(path)
                )

                # Evaluate the original clean test data.
                clean_predictions = booster.predict(
                    X_test, num_threads=8
                )

                clean_accuracy, clean_auc = calculate_metrics(
                    y_test, clean_predictions
                )

                for dataset in perturbed_datasets:

                    predictions = booster.predict(
                        dataset["X"],
                        num_threads=8,
                    )

                    perturbed_accuracy, perturbed_auc = calculate_metrics(
                            y_test, predictions
                        )

                    accuracy_change_pp = (
                            perturbed_accuracy - clean_accuracy
                        ) * 100

                    auc_change = perturbed_auc - clean_auc

                    results.append({
                        "seed": seed,
                        "model": model,
                        "max_trees": tree,
                        "max_depth": depth,
                        "tinygbdt_penalty_feature": fp,
                        "tinygbdt_penalty_split": tp,
                        "tinygbdt_forestsize": ms,
                        "feature_importance_group":
                            dataset["importance"],
                        "feature_index":
                            dataset["feature_index"],
                        "feature_name":
                            dataset["feature_name"],
                        "noise_level":
                            dataset["noise_level"],
                        "feature_std":
                            dataset["feature_std"],
                        "n_test": len(y_test),
                        "clean_accuracy": clean_accuracy,
                        "perturbed_accuracy": perturbed_accuracy,
                        "accuracy_change_pp": accuracy_change_pp,
                        "clean_roc_auc": clean_auc,
                        "perturbed_roc_auc": perturbed_auc,
                        "auc_change": auc_change,
                    })

            print(
                f"Seed {seed}, trees {tree}, depth {depth}: "
                f"90 perturbation evaluations completed."
                .replace("90", "30")
            )

    df = pd.DataFrame(results)

    # Validate the complete experimental grid.
    if len(df) != 450:
        raise ValueError(
            f"Expected 450 results, found {len(df)}."
        )

    keys = [
        "seed",
        "model",
        "max_trees",
        "max_depth",
        "tinygbdt_penalty_feature",
        "tinygbdt_penalty_split",
        "tinygbdt_forestsize",
    ]

    perturbation_keys = keys + [
        "feature_importance_group",
        "noise_level",
    ]

    if df.duplicated(perturbation_keys).any():
        raise ValueError("Duplicate perturbation results.")

    if not (df.groupby(keys).size() == 6).all():
        raise ValueError("Incomplete model evaluations.")

    if df.isna().any().any():
        raise ValueError("Missing result values.")

    numeric = df.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite result values.")

    # Verify that every variant used the same selected feature.
    matched_keys = [
        "seed",
        "max_trees",
        "max_depth",
        "feature_importance_group",
        "noise_level",
    ]

    if not (
        df.groupby(matched_keys)["feature_index"]
        .nunique() == 1
    ).all():
        raise ValueError("Unmatched feature perturbations.")

    # Create the dataset-specific failure diagnosis output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "failure_diagnosis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"{DATASET}_feature_perturbation.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nFeature perturbation analysis completed.")
    print(f"Models evaluated: {len(df[keys].drop_duplicates())}")
    print(f"Perturbation evaluations: {len(df)}")
    print(f"\nSaved: {output_path}")
    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
