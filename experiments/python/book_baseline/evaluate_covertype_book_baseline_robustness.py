# AI assistance (ChatGPT):
# Assisted with evaluation of classification performance and estimated model
# storage under perturbations.
# See the AI declaration in the report appendix.


import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.datasets import load_svmlight_file
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "book_baseline" / "covtype" / "robustness"
MODEL_DIR = ROOT / "models" / "book_baseline" / "covtype" / "robustness"
RESULT_DIR = ROOT / "results" / "book_baseline" / "covtype" / "robustness"
ANALYSIS_RESULT_DIR = (
    ROOT / "analysis" / "results" / "covtype" / "book_baseline"
)

SCENARIOS = [
    "noise_features_4",
    "noise_features_8",
    "noise_features_16",
    "label_noise_10",
    "label_noise_20",
    "training_subset_10",
    "training_subset_25",
    "training_subset_50",
    "distribution_shift_control",
    "distribution_shift_shift",
]

SEEDS = [42, 43, 44, 45, 46]

CONFIGURATIONS = [
    (8, 2, 0.1),
    (32, 4, 0.1),
]


def get_parameter(model_text, name):
    """Extract a parameter stored in the model file."""
    match = re.search(
        rf"^\[{re.escape(name)}:\s*([^\]]*)\]",
        model_text,
        flags=re.MULTILINE,
    )

    if match is None:
        raise ValueError(f"Missing model parameter: {name}")

    return match.group(1).strip()


def calculate_memory(model, model_text):
    """Calculate model memory using the original baseline formula."""
    stored_sizes = [
        int(value)
        for value in re.findall(
            r"^model_size=\s*(\d+)",
            model_text,
            flags=re.MULTILINE,
        )
    ]

    trees = model.dump_model()["tree_info"]

    if len(stored_sizes) != len(trees):
        raise ValueError("Model memory entries do not match tree count")

    memory_bits = 0

    for tree, stored_size in zip(trees, stored_sizes):
        leaves = tree["num_leaves"]
        expected_size = 128 * (leaves - 1) + 32 * leaves

        if stored_size != expected_size:
            raise ValueError("Model memory calculation mismatch")

        memory_bits += expected_size

    return memory_bits


def evaluate_model(scenario, seed, n_features, depth, lr):
    """Evaluate one completed Book baseline model."""

    name = f"lr-{lr}-depth-{depth}-features-{n_features}"

    data_dir = DATA_DIR / scenario / f"seed_{seed}" / f"features_{n_features}"
    model_dir = MODEL_DIR / scenario / f"seed_{seed}"

    model_path = model_dir / "final" / f"{name}.txt"
    log_path = model_dir / "final" / f"{name}.out"
    metadata_path = model_dir / "validation" / f"{name}.json"
    features_path = data_dir / "selected_features.json"
    test_path = data_dir / "covtype.test"

    for path in [
        model_path,
        log_path,
        metadata_path,
        features_path,
        test_path,
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    model_text = model_path.read_text(encoding="utf-8")
    log_text = log_path.read_text(encoding="utf-8")

    if "Finished training" not in log_text:
        raise ValueError(f"Incomplete training: {model_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features = json.loads(features_path.read_text(encoding="utf-8"))

    if int(features["n_selected_features"]) != n_features:
        raise ValueError("Incorrect number of selected features")

    best_iteration = int(metadata["best_iteration"])

    expected_parameters = {
        "seed": seed,
        "learning_rate": lr,
        "max_depth": depth,
        "num_iterations": best_iteration,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
    }

    for parameter, expected in expected_parameters.items():
        actual = float(get_parameter(model_text, parameter))

        if not np.isclose(actual, expected, rtol=1e-10, atol=1e-10):
            raise ValueError(
                f"Incorrect {parameter}: {actual}, expected {expected}"
            )

    if get_parameter(model_text, "objective") != "binary":
        raise ValueError("Expected binary classification model")

    model = lgb.Booster(model_file=str(model_path))

    if model.num_feature() != n_features + 1:
        raise ValueError("Incorrect model feature count")

    actual_trees = model.num_trees()

    if not 1 <= actual_trees <= best_iteration:
        raise ValueError("Invalid number of trees")

    # Preserve the unused LIBSVM feature column at index zero.
    X_test, y_test = load_svmlight_file(
        str(test_path),
        zero_based=True,
        n_features=n_features + 1,
    )

    if X_test[:, 0].nnz != 0:
        raise ValueError("Unused LIBSVM column is not empty")

    if not np.isfinite(X_test.data).all():
        raise ValueError("Invalid test features")

    if not np.isfinite(y_test).all():
        raise ValueError("Invalid test labels")

    probabilities = model.predict(
        X_test,
        num_iteration=actual_trees,
        num_threads=8,
    )

    if (
        len(probabilities) != len(y_test)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Invalid model predictions")

    predicted_labels = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predicted_labels)
    f1 = f1_score(y_test, predicted_labels, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)
    test_logloss = log_loss(y_test, probabilities, labels=[0, 1])

    memory_bits = calculate_memory(model, model_text)

    print(
        f"{scenario} | seed {seed} | {n_features} features | "
        f"accuracy={accuracy:.4f} | F1={f1:.4f} | "
        f"logloss={test_logloss:.4f}"
    )

    return {
        "dataset": "covtype",
        "model": "Book baseline",
        "scenario": scenario,
        "seed": seed,
        "learning_rate": lr,
        "max_depth": depth,
        "n_selected_features": n_features,
        "best_iteration": best_iteration,
        "actual_trees": actual_trees,
        "validation_logloss": metadata["validation_logloss"],
        "early_stopping_triggered": metadata["early_stopping_triggered"],
        "n_test_samples": len(y_test),
        "accuracy": float(accuracy),
        "f1": float(f1),
        "roc_auc": float(auc),
        "test_logloss": float(test_logloss),
        "memory_bits": memory_bits,
        "memory_kib": memory_bits / 8192,
        "tinygbdt_forestsize": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()

    scenarios = [args.scenario] if args.scenario else SCENARIOS
    seeds = [args.seed] if args.seed is not None else SEEDS

    results = []

    for scenario in scenarios:
        for seed in seeds:
            for n_features, depth, lr in CONFIGURATIONS:
                results.append(
                    evaluate_model(
                        scenario,
                        seed,
                        n_features,
                        depth,
                        lr,
                    )
                )

    df = pd.DataFrame(results)

    if df.duplicated(
        subset=["scenario", "seed", "n_selected_features", "max_depth"]
    ).any():
        raise ValueError("Duplicate evaluation results")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    if args.scenario and args.seed is not None:
        output = RESULT_DIR / (
            f"test-{args.scenario}-seed-{args.seed}.csv"
        )
    else:
        if args.scenario or args.seed is not None:
            raise ValueError(
                "Specify both --scenario and --seed for a test run"
            )
        if len(df) != 100:
            raise ValueError(f"Expected 100 results, got {len(df)}")
        ANALYSIS_RESULT_DIR.mkdir(parents=True, exist_ok=True)
        output = ANALYSIS_RESULT_DIR / "covertype_book_robustness.csv"

    temporary = output.with_suffix(".tmp")
    df.to_csv(temporary, index=False)
    temporary.replace(output)

    print(f"\nEvaluated {len(df)} models")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
