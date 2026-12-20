# AI assistance (ChatGPT):
# Assisted with validation of prediction intervals and quantile evaluation
# metrics.
# See the AI declaration in the report appendix.

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import mean_pinball_loss

from verify_quantile_smoke_test import (
    MODEL_DIR,
    TEST_PATH,
    get_baseline_memory,
    get_toad_memory,
    get_logged_quantile_loss,
)


QUANTILES = {
    "q05": 0.05,
    "q50": 0.50,
    "q95": 0.95,
}

MODELS = {
    "LightGBM": "baseline",
    "ToaD": "toad",
}

TARGET_COVERAGE = 0.90


def evaluate_model_variant(model_name, prefix):
    """Evaluate a complete set of quantile models."""

    predictions = {}
    memory = {}
    losses = {}

    # Load the test data with the original feature indexing.
    X_test, y_test = load_svmlight_file(
        str(TEST_PATH),
        zero_based=True,
        n_features=9,
    )

    assert len(y_test) == 4128
    assert np.all(np.isfinite(y_test))

    for suffix, alpha in QUANTILES.items():
        model_path = MODEL_DIR / f"{prefix}_{suffix}.txt"
        log_path = MODEL_DIR / f"{prefix}_{suffix}.out"

        # Load the trained quantile model.
        model = lgb.Booster(model_file=str(model_path))

        assert model.num_trees() == 32
        assert model.num_feature() == X_test.shape[1]

        # Verify the stored quantile parameter.
        assert np.isclose(float(model.params["alpha"]), alpha)

        # Generate and validate predictions.
        pred = model.predict(X_test)

        assert pred.shape == y_test.shape
        assert np.all(np.isfinite(pred))

        predictions[suffix] = pred

        # Independently verify the logged quantile loss.
        loss = mean_pinball_loss(y_test, pred, alpha=alpha)
        logged_loss = get_logged_quantile_loss(log_path)

        assert np.isclose(
            loss,
            logged_loss,
            rtol=1e-5,
            atol=1e-7,
        ), f"Quantile loss mismatch for {suffix}."

        losses[suffix] = loss

        # Calculate estimated model memory.
        if model_name == "LightGBM":
            memory[suffix] = get_baseline_memory(model_path)
        else:
            memory[suffix] = get_toad_memory(log_path)

        assert memory[suffix] > 0

    lower = predictions["q05"]
    median = predictions["q50"]
    upper = predictions["q95"]

    # Detect quantile crossing without modifying predictions.
    bound_crossing = lower > upper

    quantile_crossing = (
        (lower > median)
        | (median > upper)
        | bound_crossing
    )

    # Calculate empirical coverage using the original bounds.
    covered = (y_test >= lower) & (y_test <= upper)
    coverage = np.mean(covered)

    coverage_error = abs(coverage - TARGET_COVERAGE)

    # Calculate empirical tail probabilities.
    lower_tail = np.mean(y_test < lower)
    upper_tail = np.mean(y_test > upper)

    # Calculate interval widths for valid bounds only.
    widths = upper - lower
    valid_widths = widths[~bound_crossing]

    mean_width = (
        np.mean(valid_widths)
        if len(valid_widths) > 0
        else np.nan
    )

    median_width = (
        np.median(valid_widths)
        if len(valid_widths) > 0
        else np.nan
    )

    # Evaluate the median point prediction.
    median_rmse = np.sqrt(np.mean((y_test - median) ** 2))

    # Calculate the memory of the separate quantile models.
    interval_memory = memory["q05"] + memory["q95"]
    total_memory = sum(memory.values())

    # Validate the calculated metrics.
    assert 0 <= coverage <= 1
    assert 0 <= lower_tail <= 1
    assert 0 <= upper_tail <= 1
    assert np.all(valid_widths >= 0)

    # Coverage and tail probabilities must sum to one
    # when no prediction bounds cross.
    if not np.any(bound_crossing):
        assert np.isclose(
            coverage + lower_tail + upper_tail,
            1.0,
        )

    print(f"\n{'=' * 50}")
    print(f"Evaluating {model_name}")
    print(f"{'=' * 50}")

    print(f"Test observations: {len(y_test)}")

    print("\nQuantile losses:")
    for suffix, loss in losses.items():
        print(f"  {suffix}: {loss:.8f}")

    print("\nPrediction interval metrics:")
    print(f"  Target coverage: {TARGET_COVERAGE:.2%}")
    print(f"  Empirical coverage: {coverage:.2%}")
    print(f"  Absolute coverage error: {coverage_error * 100:.2f} pp")
    print(f"  Lower-tail probability: {lower_tail:.2%}")
    print(f"  Upper-tail probability: {upper_tail:.2%}")
    print(f"  Mean interval width: {mean_width:.6f}")
    print(f"  Median interval width: {median_width:.6f}")
    print(f"  Median prediction RMSE: {median_rmse:.6f}")

    print("\nQuantile crossing:")
    print(f"  Bound crossings: {np.sum(bound_crossing)}")
    print(f"  Bound crossing rate: {np.mean(bound_crossing):.2%}")
    print(f"  Any quantile crossings: {np.sum(quantile_crossing)}")
    print(f"  Quantile crossing rate: {np.mean(quantile_crossing):.2%}")

    print("\nEstimated model memory:")
    for suffix, bits in memory.items():
        print(f"  {suffix}: {bits} bits")

    print(f"  Interval memory: {interval_memory} bits")
    print(f"  Interval memory: {interval_memory / 8192:.6f} KiB")
    print(f"  Total memory: {total_memory} bits")
    print(f"  Total memory: {total_memory / 8192:.6f} KiB")

    print("\nAll validation checks passed.")

    return {
        "coverage": coverage,
        "coverage_error": coverage_error,
        "mean_width": mean_width,
        "median_rmse": median_rmse,
        "crossing_rate": np.mean(quantile_crossing),
        "interval_memory": interval_memory,
        "total_memory": total_memory,
    }


def main():
    """Validate and compare complete prediction intervals."""

    results = {}

    for model_name, prefix in MODELS.items():
        results[model_name] = evaluate_model_variant(
            model_name,
            prefix,
        )

    baseline = results["LightGBM"]
    toad = results["ToaD"]

    interval_reduction = (
        1 - toad["interval_memory"] / baseline["interval_memory"]
    ) * 100

    total_reduction = (
        1 - toad["total_memory"] / baseline["total_memory"]
    ) * 100

    print(f"\n{'=' * 50}")
    print("Model comparison")
    print(f"{'=' * 50}")

    print(f"Interval memory reduction: {interval_reduction:.2f}%")
    print(f"Total memory reduction: {total_reduction:.2f}%")

    print(
        "Interval compression factor: "
        f"{baseline['interval_memory'] / toad['interval_memory']:.2f}x"
    )

    print(
        "Total compression factor: "
        f"{baseline['total_memory'] / toad['total_memory']:.2f}x"
    )

    print("\nPrediction interval validation completed successfully.")


if __name__ == "__main__":
    main()
