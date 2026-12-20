# AI assistance (ChatGPT):
# Assisted with model configuration validation, classification performance
# evaluation and memory estimation.
# See the AI declaration in the report appendix.

import argparse
import json
import re
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.datasets import load_svmlight_file
from select_covertype_best_iteration import select_best_iteration




ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "book_baseline" / "covtype"
MODEL_DIR = ROOT / "models" / "book_baseline"
RESULT_DIR = ROOT / "results" / "book_baseline"

DATASET = "covtype"

SEEDS = [42, 43, 44, 45, 46]
LEARNING_RATES = [0.01, 0.05, 0.1]
DEPTHS = [2, 4]
FEATURE_COUNTS = [8, 16, 32]

MAX_TREES = 256
PATIENCE = 20

N_TRAIN = 464809
N_VALID = 92962
N_TEST = 116203


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def get_parameter(model_text, name):
    """Extract a parameter from a saved model."""

    pattern = rf"^\[{re.escape(name)}:\s*([^\]]*)\]"

    match = re.search(
        pattern,
        model_text,
        flags=re.MULTILINE,
    )

    require(
        match is not None,
        f"Missing model parameter: {name}",
    )

    return match.group(1).strip()


def verify_parameters(model_text, expected_parameters):
    """Verify numeric model parameters."""

    for name, expected in expected_parameters.items():

        actual = float(get_parameter(model_text, name))

        require(
            np.isclose(actual, expected, rtol=1e-12, atol=1e-12),
            f"Incorrect parameter {name}: {actual}",
        )


def calculate_memory(model, model_text):
    """Verify and calculate estimated model memory in bits."""

    stored_sizes = [
        int(value)
        for value in re.findall(
            r"^model_size=\s*(\d+)",
            model_text,
            flags=re.MULTILINE,
        )
    ]

    tree_info = model.dump_model()["tree_info"]

    require(
        len(stored_sizes) == len(tree_info),
        "Incorrect number of memory entries",
    )

    calculated_sizes = []

    for tree, stored_size in zip(tree_info, stored_sizes):

        n_leaves = tree["num_leaves"]

        # Reproduce the baseline memory formula from src/io/tree.cpp.
        expected_size = (
            128 * (n_leaves - 1)
            + 32 * n_leaves
        )

        require(
            stored_size == expected_size,
            f"Memory mismatch for tree {tree['tree_index']}",
        )

        calculated_sizes.append(expected_size)

    memory_bits = sum(calculated_sizes)

    require(memory_bits > 0, "Invalid model memory")

    return memory_bits


def load_test_data(path, n_features):
    """Load the independent test dataset."""

    # Preserve the unused LIBSVM feature at index zero.
    X_test, y_test = load_svmlight_file(
        str(path),
        zero_based=True,
        n_features=n_features + 1,
    )

    require(
        X_test.shape == (N_TEST, n_features + 1),
        "Incorrect test dataset shape",
    )

    require(
        X_test[:, 0].nnz == 0,
        "Unused feature column is not empty",
    )

    require(
        np.isfinite(X_test.data).all(),
        "Non-finite test features",
    )

    require(
        np.isfinite(y_test).all(),
        "Non-finite test targets",
    )

    return X_test, y_test


def evaluate_configuration(seed, lr, depth, n_features):
    """Evaluate one book-based baseline configuration."""

    name = f"lr-{lr}-depth-{depth}-features-{n_features}"

    print(f"\nEvaluating seed {seed}: {name}")

    subset_dir = (
        DATA_DIR / f"seed_{seed}" / f"features_{n_features}"
    )

    seed_model_dir = MODEL_DIR / "covtype" / f"seed_{seed}"

    validation_dir = seed_model_dir / "validation"
    final_dir = seed_model_dir / "final"

    validation_model_path = validation_dir / f"{name}.txt"
    validation_log_path = validation_dir / f"{name}.out"
    validation_metadata_path = validation_dir / f"{name}.json"

    final_model_path = final_dir / f"{name}.txt"
    final_log_path = final_dir / f"{name}.out"

    valid_path = subset_dir / f"{DATASET}.valid"
    test_path = subset_dir / f"{DATASET}.test"

    feature_metadata_path = (
        subset_dir / "selected_features.json"
    )

    # Load validation and feature selection metadata.
    validation_metadata = json.loads(
        validation_metadata_path.read_text(encoding="utf-8")
    )

    feature_metadata = json.loads(
        feature_metadata_path.read_text(encoding="utf-8")
    )

    require(
        feature_metadata["seed"] == seed,
        "Incorrect feature selection seed",
    )

    require(
        feature_metadata["dataset"] == DATASET,
        "Incorrect feature selection dataset",
    )

    require(
        feature_metadata["n_selected_features"] == n_features,
        "Incorrect selected feature count",
    )

    selected_names = feature_metadata["selected_feature_names"]

    require(
        len(selected_names) == n_features
        and len(set(selected_names)) == n_features,
        "Invalid selected feature names",
    )

    retained_gain = sum(
        entry["gain_share"]
        for entry in feature_metadata["feature_ranking"]
        if entry["feature_name"] in selected_names
    )

    # Verify the validation model configuration.
    validation_model_text = validation_model_path.read_text(
        encoding="utf-8"
    )

    common_parameters = {
        "seed": seed,
        "learning_rate": lr,
        "max_depth": depth,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
    }

    verify_parameters(
        validation_model_text,
        {
            **common_parameters,
            "num_iterations": MAX_TREES,
            "early_stopping_round": PATIENCE,
            "early_stopping_min_delta": 0,
        },
    )

    relative_data_dir = (
        f"data/book_baseline/covtype/seed_{seed}/features_{n_features}"
    )

    require(
        get_parameter(validation_model_text, "data")
        == f"{relative_data_dir}/{DATASET}.train",
        "Incorrect validation training dataset",
    )

    require(
        get_parameter(validation_model_text, "valid")
        == f"{relative_data_dir}/{DATASET}.valid",
        "Incorrect validation dataset",
    )

    # Independently verify the selected validation iteration.
    verified_metadata = select_best_iteration(
        validation_model_path,
        validation_log_path,
        valid_path,
    )

    for key, value in verified_metadata.items():

        if isinstance(value, float):
            require(
                np.isclose(
                    validation_metadata[key],
                    value,
                    rtol=1e-10,
                    atol=1e-12,
                ),
                f"Validation metadata mismatch: {key}",
            )

        else:
            require(
                validation_metadata[key] == value,
                f"Validation metadata mismatch: {key}",
            )

    best_iteration = verified_metadata["best_iteration"]

    require(
        1 <= best_iteration
        <= verified_metadata["saved_trees"]
        <= MAX_TREES,
        "Invalid selected iteration",
    )

    require(
        verified_metadata["n_validation_samples"] == N_VALID,
        "Incorrect validation sample count",
    )

    print("Validation metadata: PASS")

    # Verify the final model and training log.
    final_model_text = final_model_path.read_text(
        encoding="utf-8"
    )

    final_log_text = final_log_path.read_text(
        encoding="utf-8"
    )

    require(
        "Finished training" in final_log_text,
        "Final training did not finish",
    )

    require(
        f"Number of data points in the train set: {N_TRAIN},"
        in final_log_text,
        "Incorrect final training sample count",
    )
    require(
        re.search(r"valid_\d+\s+binary_logloss\s*:", final_log_text) is None,
        "Unexpected validation metrics during final training",
    )

    verify_parameters(
        final_model_text,
        {
            **common_parameters,
            "num_iterations": best_iteration,
            "early_stopping_round": 0,
        },
    )

    require(
        get_parameter(final_model_text, "objective")
        == "binary",
        "Incorrect final model objective",
    )

    require(
        get_parameter(final_model_text, "data")
        == f"{relative_data_dir}/{DATASET}.full_train",
        "Incorrect final training dataset",
    )

    require(
        get_parameter(final_model_text, "valid") == "",
        "Validation was not disabled during final training",
    )

    model = lgb.Booster(
        model_file=str(final_model_path)
    )

    require(
        model.num_feature() == n_features + 1,
        "Incorrect final model feature count",
    )

    actual_trees = model.num_trees()

    require(
        1 <= actual_trees <= best_iteration,
        "Invalid final model tree count",
    )

    if actual_trees < best_iteration:

        require(
            "Stopped training because there are no more leaves"
            in final_log_text,
            "Unexpected reduction in final tree count",
        )

        print(
            f"Final training stopped after {actual_trees} trees"
        )

    print("Final model configuration: PASS")

    # Evaluate the final model on the independent test set.
    X_test, y_test = load_test_data(
        test_path,
        n_features,
    )

    predictions = model.predict(
        X_test,
        num_iteration=actual_trees,
        num_threads=8,
    )

    require(
        predictions.shape == y_test.shape
        and np.isfinite(predictions).all(),
        "Invalid test predictions",
    )

       # Convert predicted probabilities to binary class labels.
    predicted_labels = (predictions >= 0.5).astype(int)

    # Evaluate classification performance.
    accuracy = float(accuracy_score(y_test, predicted_labels))
    roc_auc = float(roc_auc_score(y_test, predictions))
    test_logloss = float(log_loss(y_test, predictions, labels=[0, 1]))

    require(
        np.isfinite([accuracy, roc_auc, test_logloss]).all(),
        "Invalid evaluation metrics",
    )

    # Independently verify the memory of the final model.
    memory_bits = calculate_memory(
        model,
        final_model_text,
    )

    print("Per-tree memory calculation: PASS")
    print(f"Selected iteration: {best_iteration}")
    print(f"Actual final trees: {actual_trees}")
    print(f"Test accuracy: {accuracy:.9f}")
    print(f"Test ROC AUC: {roc_auc:.9f}")
    print(f"Test log loss: {test_logloss:.9f}")
    print(f"Memory: {memory_bits} bits")
    print(f"Memory: {memory_bits / 8192:.4f} KiB")

    return {
        "dataset": DATASET,
        "model": "Book baseline",
        "seed": seed,
        "learning_rate": lr,
        "max_depth": depth,
        "n_selected_features": n_features,
        "selected_features": "|".join(selected_names),
        "retained_gain_share": retained_gain,
        "max_trees": MAX_TREES,
        "early_stopping_round": PATIENCE,
        "early_stopping_triggered": (
            verified_metadata["early_stopping_triggered"]
        ),
        "validation_completed_iterations": (
            verified_metadata["completed_iterations"]
        ),
        "validation_saved_trees": (
            verified_metadata["saved_trees"]
        ),
        "best_iteration": best_iteration,
        "validation_logloss": (
            verified_metadata["validation_logloss"]
        ),
        "actual_trees": actual_trees,
        "n_train_samples": N_TRAIN,
        "n_validation_samples": N_VALID,
        "n_test_samples": N_TEST,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "test_logloss": test_logloss,
        "memory_bits": memory_bits,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate book-based baseline models"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        choices=LEARNING_RATES,
    )

    parser.add_argument(
        "--depth",
        type=int,
        choices=DEPTHS,
    )

    parser.add_argument(
        "--features",
        type=int,
        choices=FEATURE_COUNTS,
    )

    args = parser.parse_args()

    optional_parameters = [
        args.learning_rate,
        args.depth,
        args.features,
    ]

    single_configuration = all(
        value is not None
        for value in optional_parameters
    )

    if any(
        value is not None
        for value in optional_parameters
    ) and not single_configuration:

        parser.error(
            "Specify learning rate, depth and features together"
        )

    if single_configuration:

        configurations = [
            (
                args.learning_rate,
                args.depth,
                args.features,
            )
        ]

    else:

        configurations = list(
            product(
                LEARNING_RATES,
                DEPTHS,
                FEATURE_COUNTS,
            )
        )

    results = []

    for lr, depth, n_features in configurations:

        results.append(
            evaluate_configuration(
                args.seed,
                lr,
                depth,
                n_features,
            )
        )

    df = pd.DataFrame(results)

    require(
        len(df) == len(configurations),
        "Incorrect number of evaluated configurations",
    )

    require(
        not df.duplicated(
            subset=[
                "seed",
                "learning_rate",
                "max_depth",
                "n_selected_features",
            ]
        ).any(),
        "Duplicate configurations",
    )

    output_dir = (
        RESULT_DIR / f"seed_{args.seed}" / DATASET
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Keep single-configuration tests separate from full results.
    if single_configuration:

        filename = (
            f"test-lr-{args.learning_rate}"
            f"-depth-{args.depth}"
            f"-features-{args.features}.csv"
        )

    else:
        filename = "results.csv"

    output_path = output_dir / filename
    temporary_path = output_path.with_suffix(".tmp")

    df.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)

    print(f"\nEvaluated configurations: {len(df)}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
