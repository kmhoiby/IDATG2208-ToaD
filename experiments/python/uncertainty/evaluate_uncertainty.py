import argparse
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import mean_pinball_loss

# AI assistance (ChatGPT):
# Assisted with quantile model evaluation, prediction interval
# metrics and model storage estimation.
# See the AI declaration in the report appendix.

ROOT = Path(__file__).resolve().parents[2]

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]

MODEL_SIZES = [
    (32, 2),
    (128, 4),
    (256, 8),
]

MODEL_VARIANTS = [
    ("LightGBM", 0, 0, 0),
    ("ToaD", 0, 0, 6400000),
    ("ToaD", 16, 0, 6400000),
    ("ToaD", 0, 0.25, 6400000),
    ("ToaD", 16, 0.25, 6400000),
]

QUANTILES = {
    "q05": 0.05,
    "q50": 0.50,
    "q95": 0.95,
}

TARGET_COVERAGE = 0.90

MEMORY_COMPONENTS = [
    "Bits Bool Thresholds",
    "Bits float thresholds",
    "Bits References inside Trees",
    "Bits Feature Threshold mapping",
    "Bits Feature float leaves",
]


def get_baseline_memory(content):
    """Calculate estimated baseline model memory in bits."""

    sizes = re.findall(
        r"^model_size=(\d+)",
        content,
        re.MULTILINE,
    )

    if not sizes:
        raise ValueError("No model_size entries found.")

    return sum(int(size) for size in sizes)


def get_toad_memory(content):
    """Calculate estimated ToaD memory from the final log entries."""

    total_bits = 0

    for component in MEMORY_COMPONENTS:
        matches = re.findall(
            rf"{re.escape(component)}:\s*(\d+)",
            content,
        )

        if not matches:
            raise ValueError(
                f"Missing memory component: {component}"
            )

        total_bits += int(matches[-1])

    return total_bits


def get_logged_quantile_loss(content):
    """Extract the final validation quantile loss."""

    matches = re.findall(
        r"valid_1 quantile\s*:\s*([0-9.eE+-]+)",
        content,
    )

    if not matches:
        raise ValueError("No validation quantile loss found.")

    return float(matches[-1])


def get_model_path(seed, model, tree, depth, fp, tp, ms, suffix):
    """Construct the expected model path."""

    model_dir = ROOT / "models/uncertainty" / f"seed_{seed}"

    if model == "LightGBM":
        directory = model_dir / f"{DATASET}-baseline"

        filename = (
            f"data-{DATASET}-baseline"
            f"-tree-{tree}-depth-{depth}-{suffix}.txt"
        )

    else:
        directory = model_dir / DATASET

        filename = (
            f"data-{DATASET}ms-{ms}"
            f"-fp-{fp}-tp-{tp}"
            f"-tree-{tree}-depth-{depth}-{suffix}.txt"
        )

    return directory / filename


def evaluate_quantile(
    model_path,
    model_name,
    alpha,
    X_test,
    y_test,
    seed,
    tree,
    depth,
    fp,
    tp,
    ms,
):
    """Validate and evaluate an individual quantile model."""

    log_path = model_path.with_suffix(".out")

    if not model_path.is_file() or not log_path.is_file():
        raise FileNotFoundError(
            f"Missing model or log: {model_path}"
        )

    model_content = model_path.read_text(encoding="utf-8")
    log_content = log_path.read_text(encoding="utf-8")

    if "Finished training" not in log_content:
        raise ValueError(
            f"Incomplete training run: {log_path}"
        )

    # Validate the stored training parameters.
    expected_parameters = {
        "alpha": alpha,
        "seed": seed,
        "num_iterations": tree,
        "max_depth": depth,
        "tinygbdt_penalty_feature": fp,
        "tinygbdt_penalty_split": tp,
        "tinygbdt_forestsize": ms,
    }

    for key, expected in expected_parameters.items():
        match = re.search(
            rf"^\[{re.escape(key)}:\s*([^\]]+)\]",
            model_content,
            re.MULTILINE,
        )

        if match is None:
            raise ValueError(
                f"Missing parameter {key}: {model_path}"
            )

        actual = float(match.group(1))

        if not np.isclose(actual, expected):
            raise ValueError(
                f"Parameter mismatch for {key}: "
                f"expected {expected}, found {actual}"
            )

    if "objective=quantile" not in model_content:
        raise ValueError(
            f"Incorrect objective: {model_path}"
        )

    # Load the trained model.
    model = lgb.Booster(model_file=str(model_path))

    if model.num_feature() != X_test.shape[1]:
        raise ValueError(
            f"Feature count mismatch: {model_path}"
        )

    # Record the actual number of trained trees.
    actual_trees = model.num_trees()

    if not 0 < actual_trees <= tree:
        raise ValueError(
            f"Unexpected number of trees: {model_path}"
        )

    # Generate and validate predictions.
    predictions = model.predict(X_test, num_threads=8)

    if predictions.shape != y_test.shape:
        raise ValueError(
            f"Prediction shape mismatch: {model_path}"
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            f"Non-finite predictions: {model_path}"
        )

    # Independently calculate the quantile loss.
    loss = mean_pinball_loss(
        y_test,
        predictions,
        alpha=alpha,
    )

    logged_loss = get_logged_quantile_loss(log_content)

    if not np.isclose(
        loss,
        logged_loss,
        rtol=1e-5,
        atol=1e-7,
    ):
        raise ValueError(
            f"Quantile loss mismatch: {model_path}"
        )

    # Calculate estimated model memory.
    if model_name == "LightGBM":
        memory_bits = get_baseline_memory(model_content)
    else:
        memory_bits = get_toad_memory(log_content)

    if memory_bits <= 0:
        raise ValueError(
            f"Invalid model memory: {model_path}"
        )

    return {
        "predictions": predictions,
        "pinball_loss": loss,
        "memory_bits": memory_bits,
        "actual_trees": actual_trees,
    }


def evaluate_configuration(
    seed,
    model,
    tree,
    depth,
    fp,
    tp,
    ms,
    X_test,
    y_test,
):
    """Evaluate a complete set of three quantile models."""

    quantile_results = {}

    for suffix, alpha in QUANTILES.items():
        model_path = get_model_path(
            seed, model, tree, depth,
            fp, tp, ms, suffix,
        )

        quantile_results[suffix] = evaluate_quantile(
            model_path,
            model,
            alpha,
            X_test,
            y_test,
            seed,
            tree,
            depth,
            fp,
            tp,
            ms,
        )

    lower = quantile_results["q05"]["predictions"]
    median = quantile_results["q50"]["predictions"]
    upper = quantile_results["q95"]["predictions"]

    # Retain the original quantile predictions rather than sorting them.
    # Crossed bounds are counted as invalid and uncovered intervals,
    # ensuring that post-processing does not conceal model failures.
    bound_crossing = lower > upper

    quantile_crossing = (
        (lower > median)
        | (median > upper)
        | bound_crossing
    )

    # Calculate empirical coverage using the original bounds.
    covered = (y_test >= lower) & (y_test <= upper)
    coverage = np.mean(covered)

    lower_tail = np.mean(y_test < lower)
    upper_tail = np.mean(y_test > upper)

    # Calculate widths for valid prediction intervals only.
    widths = upper - lower
    valid_widths = widths[~bound_crossing]

    if len(valid_widths) == 0:
        raise ValueError("No valid prediction intervals.")

    mean_width = np.mean(valid_widths)
    median_width = np.median(valid_widths)

    # Verify the coverage decomposition when bounds do not cross.
    if not np.any(bound_crossing):
        if not np.isclose(
            coverage + lower_tail + upper_tail,
            1.0,
        ):
            raise ValueError("Invalid coverage decomposition.")

    # Evaluate the median point prediction.
    median_rmse = np.sqrt(
        np.mean((y_test - median) ** 2)
    )

    median_mae = np.mean(
        np.abs(y_test - median)
    )

    # Calculate memory for the interval and all three models.
    # The prediction interval requires the lower and upper quantile models.
    # Include the median model only when reporting total model storage.
    interval_memory = (
        quantile_results["q05"]["memory_bits"]
        + quantile_results["q95"]["memory_bits"]
    )

    total_memory = sum(
        result["memory_bits"]
        for result in quantile_results.values()
    )

    row = {
        "model": model,
        "seed": seed,
        "max_trees": tree,
        "max_depth": depth,
        "tinygbdt_penalty_feature": fp,
        "tinygbdt_penalty_split": tp,
        "tinygbdt_forestsize": ms,
        "n_test": len(y_test),
        "target_coverage": TARGET_COVERAGE,
        "coverage": coverage,
        "coverage_error": abs(coverage - TARGET_COVERAGE),
        "lower_tail": lower_tail,
        "upper_tail": upper_tail,
        "mean_interval_width": mean_width,
        "median_interval_width": median_width,
        "bound_crossing_rate": np.mean(bound_crossing),
        "quantile_crossing_rate": np.mean(quantile_crossing),
        "median_rmse": median_rmse,
        "median_mae": median_mae,
        "interval_memory_bits": interval_memory,
        "total_memory_bits": total_memory,
    }

    # Retain individual quantile metrics for further analysis.
    for suffix, result in quantile_results.items():
        row[f"pinball_loss_{suffix}"] = result["pinball_loss"]
        row[f"memory_bits_{suffix}"] = result["memory_bits"]
        row[f"actual_trees_{suffix}"] = result["actual_trees"]

    return row


def main():
    """Evaluate all uncertainty configurations for one seed."""

    parser = argparse.ArgumentParser(
        description="Evaluate California Housing prediction intervals."
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42,
    )

    args = parser.parse_args()
    seed = args.seed

    test_path = (
        ROOT / "data" / f"seed_{seed}" / f"{DATASET}.test"
    )

    # Preserve the feature indexing used during training.
    X_test, y_test = load_svmlight_file(
        str(test_path),
        zero_based=True,
        n_features=9,
    )

    if len(y_test) != 4128:
        raise ValueError("Unexpected test set size.")

    if not np.all(np.isfinite(y_test)):
        raise ValueError("Non-finite test labels.")

    rows = []

    for tree, depth in MODEL_SIZES:
        for model, fp, tp, ms in MODEL_VARIANTS:
            print(
                f"Evaluating {model}: "
                f"trees={tree}, depth={depth}, "
                f"FP={fp}, TP={tp}, seed={seed}"
            )

            row = evaluate_configuration(
                seed,
                model,
                tree,
                depth,
                fp,
                tp,
                ms,
                X_test,
                y_test,
            )

            rows.append(row)

            print(
                f"  Coverage: {row['coverage']:.2%}, "
                f"Width: {row['mean_interval_width']:.4f}, "
                f"Interval memory: "
                f"{row['interval_memory_bits'] / 8192:.4f} KiB"
            )

    df = pd.DataFrame(rows)

    expected_rows = len(MODEL_SIZES) * len(MODEL_VARIANTS)

    if len(df) != expected_rows:
        raise ValueError("Unexpected number of result rows.")

    # Validate configuration uniqueness.
    keys = [
        "model",
        "seed",
        "max_trees",
        "max_depth",
        "tinygbdt_penalty_feature",
        "tinygbdt_penalty_split",
        "tinygbdt_forestsize",
    ]

    if df.duplicated(subset=keys).any():
        raise ValueError("Duplicate model configurations.")

    # Validate numeric results.
    numeric = df.select_dtypes(include=[np.number])

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite evaluation results.")

    output_dir = (
        ROOT / "results/uncertainty"
        / f"seed_{seed}" / DATASET
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "results.csv"
    temporary_path = output_dir / "results.tmp"

    # Save results atomically after all checks have passed.
    df.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)

    print(f"\nSaved {len(df)} configurations to:")
    print(output_path)
    print("Uncertainty evaluation completed successfully.")


if __name__ == "__main__":
    main()
