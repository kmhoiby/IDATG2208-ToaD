# AI assistance (ChatGPT):
# Assisted with evaluation of textbook-based models trained on perturbed
# datasets.
# See the AI declaration in the report appendix.

import argparse
import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.datasets import load_svmlight_file
from sklearn.metrics import mean_squared_error, r2_score

from evaluate_book_baseline import (
    ROOT,
    DATASET,
    SEEDS,
    MAX_TREES,
    PATIENCE,
    require,
    get_parameter,
    verify_parameters,
    calculate_memory,
)

from get_book_baseline_robustness_dataset import SCENARIOS
from select_best_iteration import select_best_iteration


DATA_DIR = ROOT / "data" / "book_baseline" / "robustness"
MODEL_DIR = ROOT / "models" / "book_baseline" / "robustness"
RESULT_DIR = ROOT / "results" / "book_baseline" / "robustness"

LEARNING_RATE = 0.1
N_FEATURES = 6
DEPTHS = [2, 4]

SHIFT_TEST_COUNTS = {
    42: 2398,
    43: 2411,
    44: 2349,
    45: 2335,
    46: 2330,
}


def get_sample_counts(scenario, seed):
    """Return the expected sample counts for a robustness scenario."""

    _, n_train = SCENARIOS[scenario]

    n_valid = int(np.ceil(n_train * 0.2))
    n_inner_train = n_train - n_valid

    n_test = (
        SHIFT_TEST_COUNTS[seed]
        if scenario.startswith("distribution_shift")
        else 4128
    )

    return n_train, n_inner_train, n_valid, n_test


def load_test_data(path, n_features, n_test):
    """Load the independent robustness test dataset."""

    # Preserve the unused LIBSVM feature at index zero.
    X_test, y_test = load_svmlight_file(
        str(path),
        zero_based=True,
        n_features=n_features + 1,
    )

    require(
        X_test.shape == (n_test, n_features + 1),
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


def evaluate_configuration(scenario, seed, depth):
    """Evaluate one book-based robustness configuration."""

    lr = LEARNING_RATE
    n_features = N_FEATURES

    n_train, n_inner_train, n_valid, n_test = (
        get_sample_counts(scenario, seed)
    )

    name = f"lr-{lr}-depth-{depth}-features-{n_features}"

    print(f"\nEvaluating {scenario}, seed {seed}: {name}")

    subset_dir = (
        DATA_DIR
        / scenario
        / f"seed_{seed}"
        / f"features_{n_features}"
    )

    seed_model_dir = (
        MODEL_DIR
        / scenario
        / f"seed_{seed}"
    )

    validation_dir = seed_model_dir / "validation"
    final_dir = seed_model_dir / "final"

    validation_model_path = validation_dir / f"{name}.txt"
    validation_log_path = validation_dir / f"{name}.out"
    validation_metadata_path = validation_dir / f"{name}.json"

    final_model_path = final_dir / f"{name}.txt"
    final_log_path = final_dir / f"{name}.out"

    valid_path = subset_dir / f"{DATASET}.valid"
    test_path = subset_dir / f"{DATASET}.test"

    # Load validation and feature selection metadata.
    validation_metadata = json.loads(
        validation_metadata_path.read_text(encoding="utf-8")
    )

    feature_metadata = json.loads(
        (subset_dir / "selected_features.json").read_text(
            encoding="utf-8"
        )
    )

    expected_metadata = {
        "dataset": DATASET,
        "scenario": scenario,
        "seed": seed,
        "n_selected_features": n_features,
        "n_input_features": SCENARIOS[scenario][0],
        "importance_type": "gain",
    }

    for key, expected in expected_metadata.items():
        require(
            feature_metadata[key] == expected,
            f"Incorrect feature metadata: {key}",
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

    require(
        np.isclose(
            retained_gain,
            feature_metadata["retained_gain_share"],
            rtol=1e-12,
            atol=1e-12,
        ),
        "Incorrect retained gain share",
    )

    n_noise_selected = sum(
        name.startswith("Noise_")
        for name in selected_names
    )

    require(
        n_noise_selected
        == feature_metadata["n_selected_noise_features"],
        "Incorrect selected noise feature count",
    )

    # Verify the validation model configuration.
    validation_model_text = validation_model_path.read_text(
        encoding="utf-8"
    )

    validation_log_text = validation_log_path.read_text(
        encoding="utf-8"
    )

    common_parameters = {
        "seed": seed,
        "learning_rate": lr,
        "max_depth": depth,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
        "num_threads": 8,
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

    relative_data_dir = subset_dir.relative_to(ROOT).as_posix()

    require(
        get_parameter(validation_model_text, "objective")
        == "regression",
        "Incorrect validation model objective",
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

    require(
        "Finished training" in validation_log_text,
        "Validation training did not finish",
    )

    require(
        f"Number of data points in the train set: {n_inner_train},"
        in validation_log_text,
        "Incorrect inner training sample count",
    )

    # Recompute the best validation iteration.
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
        verified_metadata["n_validation_samples"] == n_valid,
        "Incorrect validation sample count",
    )

    print("Validation model configuration: PASS")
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
        f"Number of data points in the train set: {n_train},"
        in final_log_text,
        "Incorrect final training sample count",
    )

    require(
        re.search(
            r"valid_\d+\s+rmse\s*:",
            final_log_text,
        ) is None,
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
        == "regression",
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
        n_test,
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

    mse = float(
        mean_squared_error(y_test, predictions)
    )

    rmse = float(np.sqrt(mse))

    r2 = float(
        r2_score(y_test, predictions)
    )

    require(
        np.isfinite([mse, rmse, r2]).all(),
        "Invalid evaluation metrics",
    )

    # Reuse the verified baseline memory calculation.
    memory_bits = calculate_memory(
        model,
        final_model_text,
    )

    print("Per-tree memory calculation: PASS")
    print(f"Selected iteration: {best_iteration}")
    print(f"Actual final trees: {actual_trees}")
    print(f"Test samples: {n_test}")
    print(f"Test RMSE: {rmse:.9f}")
    print(f"Test R2: {r2:.9f}")
    print(f"Memory: {memory_bits} bits")
    print(f"Memory: {memory_bits / 8192:.4f} KiB")

    return {
        "dataset": DATASET,
        "model": "Book baseline",
        "scenario": scenario,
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
        "validation_rmse": (
            verified_metadata["validation_rmse"]
        ),
        "actual_trees": actual_trees,
        "n_train_samples": n_train,
        "n_validation_samples": n_valid,
        "n_test_samples": n_test,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "memory_bits": memory_bits,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
        "n_input_features": feature_metadata["n_input_features"],
        "n_selected_noise_features": n_noise_selected,
        "n_inner_train_samples": n_inner_train,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate book-based robustness models"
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

    parser.add_argument(
        "--depth",
        type=int,
        choices=DEPTHS,
    )

    args = parser.parse_args()

    depths = (
        [args.depth]
        if args.depth is not None
        else DEPTHS
    )

    results = [
        evaluate_configuration(
            args.scenario,
            args.seed,
            depth,
        )
        for depth in depths
    ]

    df = pd.DataFrame(results)

    require(
        len(df) == len(depths),
        "Incorrect number of evaluated configurations",
    )

    require(
        not df.duplicated(
            ["scenario", "seed", "max_depth"]
        ).any(),
        "Duplicate configurations",
    )

    output_dir = (
        RESULT_DIR
        / args.scenario
        / f"seed_{args.seed}"
        / DATASET
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Keep single-configuration tests separate from full results.
    if args.depth is not None:
        filename = (
            f"test-lr-{LEARNING_RATE}"
            f"-depth-{args.depth}"
            f"-features-{N_FEATURES}.csv"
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
