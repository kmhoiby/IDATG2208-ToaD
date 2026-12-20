# AI assistance (ChatGPT):
# Assisted with extraction and validation of the best iteration using
# training logs and validation performance.
# See the AI declaration in the report appendix.

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file


def read_validation_history(log_text):
    """Extract validation RMSE for every logged iteration."""

    pattern = (
        r"Iteration:\s*(\d+),\s*"
        r"valid_1 rmse\s*:\s*([0-9.eE+-]+)"
    )

    history = {}

    for iteration, rmse in re.findall(pattern, log_text):

        iteration = int(iteration)
        rmse = float(rmse)

        if iteration in history:
            if history[iteration] != rmse:
                raise ValueError(
                    f"Conflicting RMSE values at iteration {iteration}"
                )

        history[iteration] = rmse

    if not history:
        raise ValueError("No validation metrics found")

    if sorted(history) != list(range(1, max(history) + 1)):
        raise ValueError("Incomplete validation history")

    if not all(
        np.isfinite(value) and value >= 0
        for value in history.values()
    ):
        raise ValueError("Invalid validation RMSE values")

    return history


def read_early_stopping(log_text):
    """Extract the early stopping event, if present."""

    pattern = (
        r"Early stopping at iteration\s+(\d+),"
        r"\s*the best iteration round is\s+(\d+)"
    )

    match = re.search(pattern, log_text)

    if match is None:
        return None

    return {
        "stop_iteration": int(match.group(1)),
        "best_iteration": int(match.group(2)),
    }


def calculate_rmse(y_true, y_pred):
    """Calculate root mean squared error."""

    return float(
        np.sqrt(np.mean((y_true - y_pred) ** 2))
    )


def select_best_iteration(model_path, log_path, valid_path):
    """Select the best retained iteration using validation data."""

    log_text = log_path.read_text(encoding="utf-8")

    if "Finished training" not in log_text:
        raise ValueError("Training did not finish successfully")

    history = read_validation_history(log_text)
    stopping_event = read_early_stopping(log_text)

    model = lgb.Booster(model_file=str(model_path))

    saved_trees = model.num_trees()

    if saved_trees < 1:
        raise ValueError("The model contains no trees")

    if saved_trees not in history:
        raise ValueError(
            "Saved tree count is missing from validation history"
        )

    # Verify that early stopping retained the expected trees.
    if stopping_event is not None:

        if saved_trees != stopping_event["best_iteration"]:
            raise ValueError(
                "Saved trees do not match early stopping iteration"
            )

        if max(history) != stopping_event["stop_iteration"]:
            raise ValueError(
                "Incorrect final logged iteration"
            )

    # Preserve the unused LIBSVM feature at index zero.
    X_valid, y_valid = load_svmlight_file(
        str(valid_path),
        zero_based=True,
        n_features=model.num_feature(),
    )

    if X_valid[:, 0].nnz != 0:
        raise ValueError("Unused feature column is not empty")

    if not np.isfinite(X_valid.data).all():
        raise ValueError("Non-finite validation features")

    if not np.isfinite(y_valid).all():
        raise ValueError("Non-finite validation targets")

    # Only consider iterations retained in the saved model.
    retained_history = {
        iteration: rmse
        for iteration, rmse in history.items()
        if iteration <= saved_trees
    }

    minimum_logged_rmse = min(retained_history.values())

    # Include near-ties caused by rounded validation metrics.
    candidate_iterations = [
        iteration
        for iteration, rmse in retained_history.items()
        if np.isclose(
            rmse,
            minimum_logged_rmse,
            rtol=1e-5,
            atol=1e-7,
        )
    ]

    candidate_scores = {}

    for iteration in candidate_iterations:

        predictions = model.predict(
            X_valid,
            num_iteration=iteration,
            num_threads=8,
        )

        if (
            predictions.shape != y_valid.shape
            or not np.isfinite(predictions).all()
        ):
            raise ValueError(
                f"Invalid predictions at iteration {iteration}"
            )

        rmse = calculate_rmse(y_valid, predictions)

        if not np.isclose(
            rmse,
            retained_history[iteration],
            rtol=1e-5,
            atol=1e-7,
        ):
            raise ValueError(
                f"Validation RMSE mismatch at iteration {iteration}"
            )

        candidate_scores[iteration] = rmse

    # Prefer fewer trees when exact RMSE values are equal.
    best_iteration = min(
        candidate_scores,
        key=lambda iteration: (
            candidate_scores[iteration],
            iteration,
        ),
    )

    return {
        "saved_trees": saved_trees,
        "completed_iterations": max(history),
        "best_iteration": best_iteration,
        "validation_rmse": candidate_scores[best_iteration],
        "logged_validation_rmse": history[best_iteration],
        "early_stopping_triggered": stopping_event is not None,
        "n_candidate_iterations": len(candidate_iterations),
        "n_validation_samples": len(y_valid),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Select the best validation iteration"
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--log",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--valid",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    result = select_best_iteration(
        args.model,
        args.log,
        args.valid,
    )

    # Save the selected iteration and validation metadata.
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = args.output.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    temporary_path.replace(args.output)

    print(f"Saved trees: {result['saved_trees']}")
    print(f"Best iteration: {result['best_iteration']}")
    print(f"Validation RMSE: {result['validation_rmse']:.9f}")
    print(
        "Early stopping triggered: "
        f"{result['early_stopping_triggered']}"
    )
    print(
        "Candidate iterations evaluated: "
        f"{result['n_candidate_iterations']}"
    )
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
