# AI assistance (ChatGPT):
# Assisted with functional validation of quantile models, losses and memory
# estimates.
# See the AI declaration in the report appendix.

from pathlib import Path
import re

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import mean_pinball_loss


ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = ROOT / "experiments/models/uncertainty/smoke_test"
TEST_PATH = ROOT / "experiments/data/seed_42/california_housing.test"

ALPHA = 0.05

MODELS = {
    "LightGBM": "baseline_q05",
    "ToaD": "toad_q05",
}

MEMORY_COMPONENTS = [
    "Bits Bool Thresholds",
    "Bits float thresholds",
    "Bits References inside Trees",
    "Bits Feature Threshold mapping",
    "Bits Feature float leaves",
]


def get_baseline_memory(model_path):
    """Calculate estimated baseline model memory in bits."""
    content = model_path.read_text(encoding="utf-8")

    sizes = re.findall(r"^model_size=(\d+)", content, re.MULTILINE)

    if not sizes:
        raise ValueError("No model_size entries found.")

    return sum(int(size) for size in sizes)


def get_toad_memory(log_path):
    """Calculate estimated ToaD memory from the final log entries."""
    content = log_path.read_text(encoding="utf-8")

    total_bits = 0

    for component in MEMORY_COMPONENTS:
        matches = re.findall(
            rf"{re.escape(component)}:\s*(\d+)",
            content,
        )

        if not matches:
            raise ValueError(f"Missing memory component: {component}")

        total_bits += int(matches[-1])

    return total_bits


def get_logged_quantile_loss(log_path):
    """Extract the final validation quantile loss."""
    content = log_path.read_text(encoding="utf-8")

    matches = re.findall(
        r"valid_1 quantile\s*:\s*([0-9.eE+-]+)",
        content,
    )

    if not matches:
        raise ValueError("No validation quantile loss found.")

    return float(matches[-1])


def main():
    """Validate the quantile smoke test models."""

    for model_name, filename in MODELS.items():
        model_path = MODEL_DIR / f"{filename}.txt"
        log_path = MODEL_DIR / f"{filename}.out"

        print(f"\n{'=' * 50}")
        print(f"Validating {model_name}")
        print(f"{'=' * 50}")

        # Load the trained model.
        model = lgb.Booster(model_file=str(model_path))

        # Preserve the feature indexing used by LightGBM.
        X_test, y_test = load_svmlight_file(
            str(TEST_PATH),
            zero_based=True,
            n_features=model.num_feature(),
        )

        # Generate lower-quantile predictions.
        predictions = model.predict(X_test)

        # Validate model and prediction properties.
        assert model.num_trees() == 32
        assert len(predictions) == len(y_test)
        assert np.all(np.isfinite(predictions))

        # Calculate the quantile loss independently.
        pinball_loss = mean_pinball_loss(
            y_test,
            predictions,
            alpha=ALPHA,
        )

        logged_loss = get_logged_quantile_loss(log_path)

        # Calculate the empirical lower-tail probability.
        below_quantile = np.mean(y_test < predictions)
        at_or_below_quantile = np.mean(y_test <= predictions)

        # Calculate estimated model memory.
        if model_name == "LightGBM":
            memory_bits = get_baseline_memory(model_path)
        else:
            memory_bits = get_toad_memory(log_path)

        assert memory_bits > 0

        memory_kib = memory_bits / (8 * 1024)

        # Allow for rounding in the training log.
        assert np.isclose(
            pinball_loss,
            logged_loss,
            rtol=1e-5,
            atol=1e-7,
        ), "Calculated and logged quantile losses do not match."

        print(f"Number of trees: {model.num_trees()}")
        print(f"Number of features: {model.num_feature()}")
        print(f"Test observations: {len(y_test)}")
        print(f"Prediction count: {len(predictions)}")
        print(f"Minimum prediction: {predictions.min():.6f}")
        print(f"Maximum prediction: {predictions.max():.6f}")
        print(f"Mean prediction: {predictions.mean():.6f}")
        print(f"Calculated pinball loss: {pinball_loss:.8f}")
        print(f"Logged quantile loss: {logged_loss:.8f}")
        print(f"Below predicted quantile: {below_quantile:.2%}")
        print(f"At or below predicted quantile: {at_or_below_quantile:.2%}")
        print(f"Expected lower-tail probability: {ALPHA:.2%}")
        print(f"Estimated model memory: {memory_bits} bits")
        print(f"Estimated model memory: {memory_kib:.6f} KiB")
        print("All validation checks passed.")

    print("\nQuantile smoke test validation completed successfully.")


if __name__ == "__main__":
    main()
