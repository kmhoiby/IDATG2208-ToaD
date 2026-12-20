# AI assistance (ChatGPT):
# Assisted with implementation of post-hoc probability calibration and
# evaluation on independent test data.
# See the AI declaration in the report appendix.

from sklearn.base import BaseEstimator, ClassifierMixin
from pathlib import Path
import subprocess
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    roc_auc_score,
)


# Project directories.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "book_baseline" / "covtype"
OUTPUT = ROOT / "analysis" / "results" / "covtype" / "calibration_task_a"

# Use five fixed seeds and one model configuration.
SEEDS = [42, 43, 44, 45, 46]
N_TREES = 128
MAX_DEPTH = 4
LEARNING_RATE = 0.1

# ToaD penalty parameters.
FEATURE_PENALTY = 16
THRESHOLD_PENALTY = 0.25
FOREST_SIZE = 6400000


def load_data(seed):
    """Load separate training, calibration, and test datasets."""

    data_dir = DATA / f"seed_{seed}"

    datasets = {}

    for split in ["train", "valid", "test"]:
        path = data_dir / f"covtype.{split}"

        X, y = load_svmlight_file(
            str(path),
            zero_based=True,
            n_features=55,
        )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"Invalid labels in {path}")

        datasets[split] = (X, y.astype(int))

    X_train, y_train = datasets["train"]
    X_valid, y_valid = datasets["valid"]
    X_test, y_test = datasets["test"]

    expected_sizes = (371847, 92962, 116203)
    actual_sizes = (len(y_train), len(y_valid), len(y_test))

    if actual_sizes != expected_sizes:
        raise ValueError(
            f"Unexpected dataset sizes: {actual_sizes}"
        )

    print(f"Seed {seed}:")
    print(f"  Training:    {X_train.shape}")
    print(f"  Calibration: {X_valid.shape}")
    print(f"  Test:        {X_test.shape}")

    return X_train, y_train, X_valid, y_valid, X_test, y_test


def train_model(seed, variant):
    """Train a model using the project's modified LightGBM binary."""

    # Locate the modified LightGBM executable.
    override = os.environ.get("LGBM")

    if override:
        candidates = [Path(override).resolve()]
    else:
        candidates = [
            ROOT.parent / "Release" / "lightgbm.exe",
            ROOT.parent / "lightgbm",
            ROOT.parent / "lightgbm.exe",
        ]

    binary = next(
        (path for path in candidates if path.is_file()),
        None,
    )

    if binary is None:
        raise FileNotFoundError(
            "LightGBM executable not found. Set LGBM explicitly."
        )

    model_dir = ROOT / "models" / "calibration_task_a" / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{variant}.txt"
    log_path = model_dir / f"{variant}.out"

    # Reuse only successfully completed training runs.
    if (
        model_path.is_file()
        and model_path.stat().st_size > 0
        and log_path.is_file()
        and "Finished training" in log_path.read_text(
            encoding="utf-8", errors="replace"
        )
    ):
        print(f"Using existing model: {model_path}")
        return model_path

    # Remove incomplete model files before retraining.
    model_path.unlink(missing_ok=True)
    train_path = DATA / f"seed_{seed}" / "covtype.train"

    if variant == "LightGBM":
        forest_size, fp, tp = 0, 0, 0
    elif variant == "ToaD":
        forest_size, fp, tp = FOREST_SIZE, FEATURE_PENALTY, THRESHOLD_PENALTY
    else:
        raise ValueError(f"Unknown variant: {variant}")

    command = [
        str(binary),
        "config=train.conf",
        "objective=binary",
        "metric=binary_logloss",
        f"train_data={train_path}",
        "valid_data=",
        f"output_model={model_path}",
        f"num_iterations={N_TREES}",
        f"max_depth={MAX_DEPTH}",
        f"learning_rate={LEARNING_RATE}",
        f"tinygbdt_forestsize={forest_size}",
        f"tinygbdt_penalty_feature={fp}",
        f"tinygbdt_penalty_split={tp}",
        f"seed={seed}",
        "num_threads=8",
    ]

    print(f"Training {variant}, seed {seed}...")

    # Save training output for reproducibility and validation.
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    if (
        not model_path.is_file()
        or model_path.stat().st_size == 0
        or "Finished training" not in log_path.read_text(
            encoding="utf-8", errors="replace"
        )
    ):
        raise RuntimeError(
            f"Training failed. Inspect log: {log_path}"
        )

    return model_path


class BoosterClassifier(ClassifierMixin, BaseEstimator):
    """Wrap a trained LightGBM Booster for sklearn calibration."""

    def __init__(self, model_path):
        self.model_path = model_path
        self.booster_ = lgb.Booster(model_file=str(model_path))
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        """Prevent retraining of the already fitted model."""
        raise RuntimeError("This model is already trained.")

    def __sklearn_is_fitted__(self):
        return True

    def predict_proba(self, X):
        probabilities = self.booster_.predict(
            X, num_threads=8
        )
        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def calibrate_model(model_path, X_valid, y_valid):
    """Calibrate a fitted model on independent validation data."""

    classifier = BoosterClassifier(model_path)

    # Freeze the trained classifier so calibration does not retrain it.
    # Fit only the probability calibration mapping on the independent
    # validation partition, leaving the test set untouched.
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(classifier),
        method="sigmoid",
    )

    calibrator.fit(X_valid, y_valid)

    return classifier, calibrator


def calculate_ece(y_true, probabilities, n_bins=10):
    """Calculate expected calibration error."""

    edges = np.linspace(0, 1, n_bins + 1)
    indices = np.digitize(probabilities, edges[1:-1])

    ece = 0.0

    for i in range(n_bins):
        mask = indices == i

        if mask.any():
            confidence = probabilities[mask].mean()
            frequency = y_true[mask].mean()

            ece += mask.mean() * abs(confidence - frequency)

    return float(ece)


def evaluate_model(model, X_test, y_test):
    """Evaluate probability quality on the untouched test set."""

    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(
            y_test, probabilities >= 0.5
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "brier_score": brier_score_loss(
            y_test, probabilities
        ),
        "ece": calculate_ece(y_test, probabilities),
    }


def main():
    """Compare models before and after probability calibration."""

    results = []

    for seed in SEEDS:
        X_train, y_train, X_valid, y_valid, X_test, y_test = (
            load_data(seed)
        )

        for variant in ["LightGBM", "ToaD"]:
            model_path = train_model(seed, variant)

            original, calibrated = calibrate_model(
                model_path, X_valid, y_valid
            )

            for stage, model in [
                ("Before calibration", original),
                ("After calibration", calibrated),
            ]:
                metrics = evaluate_model(
                    model, X_test, y_test
                )

                results.append({
                    "seed": seed,
                    "variant": variant,
                    "calibration": stage,
                    **metrics,
                })

                print(
                    f"{variant} | {stage} | "
                    f"Brier={metrics['brier_score']:.5f} | "
                    f"ECE={metrics['ece']:.5f}"
                )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        OUTPUT / "covtype_calibrated_comparison.csv",
        index=False,
    )

    print("\nCalibration comparison completed.")


if __name__ == "__main__":
    main()
