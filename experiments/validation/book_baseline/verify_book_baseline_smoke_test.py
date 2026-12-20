# AI assistance (ChatGPT):
# Assisted with validation of model parameters, early stopping, validation
# performance and memory estimates.
# See the AI declaration in the report appendix.

import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file


ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    ROOT / "experiments" / "models"
    / "book_baseline" / "smoke_test"
)

VALID_PATH = (
    ROOT / "experiments" / "data"
    / "book_baseline" / "seed_42"
    / "features_4" / "california_housing.valid"
)

CONFIGURATIONS = [
    ("lr-0.1-es-0", 0.1, 0),
    ("lr-0.1-es-20", 0.1, 20),
    ("lr-0.01-es-20", 0.01, 20),
    ("lr-0.1-es-1", 0.1, 1),
]

MAX_TREES = 256
MAX_DEPTH = 4
N_FEATURES = 4
SEED = 42


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def get_parameter(model_text, name):
    """Extract a parameter from the saved model."""

    pattern = rf"^\[{re.escape(name)}:\s*([^\]]*)\]"

    match = re.search(
        pattern,
        model_text,
        flags=re.MULTILINE,
    )

    if match is None:
        raise ValueError(f"Missing model parameter: {name}")

    return match.group(1).strip()


def read_validation_history(log_text):
    """Extract validation RMSE for each logged iteration."""

    pattern = (
        r"Iteration:\s*(\d+),\s*"
        r"valid_1 rmse\s*:\s*([0-9.eE+-]+)"
    )

    history = {}

    for iteration, rmse in re.findall(pattern, log_text):

        iteration = int(iteration)
        rmse = float(rmse)

        # Early stopping may repeat the best iteration.
        if iteration in history:
            require(
                history[iteration] == rmse,
                "Conflicting validation metrics",
            )

        history[iteration] = rmse

    require(bool(history), "No validation metrics found")

    require(
        sorted(history) == list(range(1, max(history) + 1)),
        "Incomplete validation history",
    )

    require(
        all(np.isfinite(value) and value >= 0
            for value in history.values()),
        "Invalid validation RMSE",
    )

    return history


def read_early_stopping(log_text):
    """Extract the stopping iteration and retained iteration."""

    pattern = (
        r"Early stopping at iteration\s+(\d+),"
        r"\s*the best iteration round is\s+(\d+)"
    )

    match = re.search(pattern, log_text)

    if match is None:
        return None

    return int(match.group(1)), int(match.group(2))


def verify_memory(model, model_text):
    """Verify each tree's estimated memory independently."""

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
        "Memory entries do not match saved tree count",
    )

    calculated_sizes = []

    for tree, stored_size in zip(tree_info, stored_sizes):

        n_leaves = tree["num_leaves"]

        # Reproduce the formula from src/io/tree.cpp.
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


def calculate_rmse(y_true, y_pred):
    """Calculate root mean squared error."""

    return float(
        np.sqrt(np.mean((y_true - y_pred) ** 2))
    )


def verify_model(name, learning_rate, patience, X_valid, y_valid):
    """Validate one smoke test configuration."""

    print(f"\nValidating {name}")

    model_path = MODEL_DIR / f"{name}.txt"
    log_path = MODEL_DIR / f"{name}.out"

    model_text = model_path.read_text(encoding="utf-8")
    log_text = log_path.read_text(encoding="utf-8")

    require(
        "Finished training" in log_text,
        "Training did not finish",
    )

    model = lgb.Booster(model_file=str(model_path))

    # Verify the saved training configuration.
    expected_parameters = {
        "num_iterations": MAX_TREES,
        "max_depth": MAX_DEPTH,
        "learning_rate": learning_rate,
        "early_stopping_round": patience,
        "early_stopping_min_delta": 0,
        "seed": SEED,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
    }

    for parameter, expected in expected_parameters.items():

        actual = float(
            get_parameter(model_text, parameter)
        )

        require(
            np.isclose(actual, expected),
            f"Incorrect parameter: {parameter}",
        )

    require(
        get_parameter(model_text, "objective") == "regression",
        "Incorrect model objective",
    )

    require(
        get_parameter(model_text, "data")
        == (
            "data/book_baseline/seed_42/features_4/"
            "california_housing.train"
        ),
        "Incorrect training dataset",
    )

    require(
        get_parameter(model_text, "valid")
        == (
            "data/book_baseline/seed_42/features_4/"
            "california_housing.valid"
        ),
        "Incorrect validation dataset",
    )

    require(
        model.num_feature() == N_FEATURES + 1,
        "Incorrect model feature count",
    )

    print("Model configuration: PASS")

    # Extract the validation history and stopping event.
    history = read_validation_history(log_text)
    stopping_event = read_early_stopping(log_text)

    saved_trees = model.num_trees()

    require(
        1 <= saved_trees <= MAX_TREES,
        "Invalid number of saved trees",
    )

    if stopping_event is not None:

        stop_iteration, best_iteration = stopping_event

        require(patience > 0, "Unexpected early stopping")

        require(
            stop_iteration - best_iteration == patience,
            "Incorrect early stopping patience",
        )

        require(
            saved_trees == best_iteration,
            "Saved trees do not match best iteration",
        )

        require(
            max(history) == stop_iteration,
            "Incorrect final logged iteration",
        )

        print("Early stopping tree removal: PASS")

    else:

        require(
            saved_trees == MAX_TREES,
            "Unexpected tree count without early stopping",
        )

        require(
            max(history) == MAX_TREES,
            "Incomplete training history",
        )

        print("Maximum iteration limit: PASS")

    # Verify predictions from all retained trees.
    predictions = model.predict(
        X_valid,
        num_iteration=saved_trees,
        num_threads=8,
    )

    require(
        predictions.shape == y_valid.shape
        and np.isfinite(predictions).all(),
        "Invalid validation predictions",
    )

    rmse = calculate_rmse(y_valid, predictions)

    logged_rmse = history[saved_trees]

    require(
        np.isclose(
            rmse,
            logged_rmse,
            rtol=1e-5,
            atol=1e-7,
        ),
        "Calculated RMSE does not match training log",
    )

    print("Validation RMSE: PASS")

    # Identify the best logged validation iteration.
    best_logged_iteration = min(
        history,
        key=lambda iteration: (history[iteration], iteration),
    )

    require(
        best_logged_iteration <= saved_trees,
        "Best logged iteration is not retained",
    )

    # Independently evaluate the best retained iteration.
    best_predictions = model.predict(
        X_valid,
        num_iteration=best_logged_iteration,
        num_threads=8,
    )

    best_rmse = calculate_rmse(
        y_valid,
        best_predictions,
    )

    require(
        np.isclose(
            best_rmse,
            history[best_logged_iteration],
            rtol=1e-5,
            atol=1e-7,
        ),
        "Best iteration RMSE does not match training log",
    )

    print("Best validation iteration: PASS")

    # Verify the memory of every retained tree.
    memory_bits = verify_memory(model, model_text)

    print("Per-tree memory calculation: PASS")

    print(f"Saved trees: {saved_trees}")
    print(f"Best logged iteration: {best_logged_iteration}")
    print(f"Early stopping triggered: {stopping_event is not None}")
    print(f"Logged RMSE: {logged_rmse:.6f}")
    print(f"Calculated RMSE: {rmse:.9f}")
    print(f"Best validation RMSE: {best_rmse:.9f}")
    print(f"Memory: {memory_bits} bits")
    print(f"Memory: {memory_bits / 8192:.4f} KiB")

    return {
        "predictions": predictions,
        "history": history,
        "saved_trees": saved_trees,
        "memory_bits": memory_bits,
        "early_stopping": stopping_event,
    }


def main():

    # Preserve the unused LIBSVM column at index zero.
    X_valid, y_valid = load_svmlight_file(
        str(VALID_PATH),
        zero_based=True,
        n_features=N_FEATURES + 1,
    )

    require(
        X_valid.shape == (3303, N_FEATURES + 1),
        "Unexpected validation dataset shape",
    )

    require(
        X_valid[:, 0].nnz == 0,
        "Unused feature column is not empty",
    )

    results = {}

    for name, learning_rate, patience in CONFIGURATIONS:

        results[name] = verify_model(
            name,
            learning_rate,
            patience,
            X_valid,
            y_valid,
        )

    # Compare models where early stopping was not triggered.
    model_a = results["lr-0.1-es-0"]
    model_b = results["lr-0.1-es-20"]
    model_c = results["lr-0.01-es-20"]
    model_d = results["lr-0.1-es-1"]

    require(
        model_a["history"] == model_b["history"],
        "Unexpected difference in validation history",
    )

    require(
        np.array_equal(
            model_a["predictions"],
            model_b["predictions"],
        ),
        "Unexpected prediction difference",
    )

    require(
        model_a["memory_bits"] == model_b["memory_bits"],
        "Unexpected memory difference",
    )

    print("\nInactive early stopping equivalence: PASS")

    # Verify that changing the learning rate changes predictions.
    require(
        not np.array_equal(
            model_b["predictions"],
            model_c["predictions"],
        ),
        "Learning rate did not affect predictions",
    )

    print("Shrinkage effect: PASS")

    # Verify the diagnostic early stopping event.
    require(
        model_d["early_stopping"] is not None,
        "Diagnostic early stopping was not triggered",
    )

    require(
        model_d["saved_trees"] < model_a["saved_trees"],
        "Early stopping did not reduce tree count",
    )

    require(
        model_d["memory_bits"] < model_a["memory_bits"],
        "Early stopping did not reduce memory",
    )

    print("Early stopping memory reduction: PASS")

    print("\nAll book-based baseline smoke tests passed")


if __name__ == "__main__":
    main()
