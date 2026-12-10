
from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import brier_score_loss, roc_auc_score, accuracy_score


# Project directories.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUT = ROOT / "analysis" / "results" / "covtype" / "uncertainty"

SEEDS = [42, 43, 44, 45, 46]
MODEL_SIZES = [(32, 2), (128, 4), (256, 8)]

# Use the same configurations as the robustness experiments.
VARIANTS = [
    ("LightGBM", 0, 0),
    ("ToaD (no penalties)", 0, 0),
    ("ToaD (FP only)", 16, 0),
    ("ToaD (TP only)", 0, 0.25),
    ("ToaD (FP + TP)", 16, 0.25),
]

N_BINS = 10


def model_path(seed, trees, depth, variant, fp, tp):
    """Locate an existing trained model."""

    if variant == "LightGBM":
        return (
            MODELS / f"seed_{seed}" / "covtype-baseline"
            / f"data-covtype-baseline-tree-{trees}-depth-{depth}.txt"
        )

    # Feature penalty 16 is stored as 16.0 in model filenames.
    fp_name = "16.0" if fp == 16 else "0"
    tp_name = str(tp)

    return (
        MODELS / f"seed_{seed}" / "covtype"
        / (
            f"data-covtypems-6400000-fp-{fp_name}-tp-{tp_name}"
            f"-tree-{trees}-depth-{depth}.txt"
        )
    )


def calculate_calibration(y_true, probabilities):
    """Calculate Brier score, ECE, and reliability diagram data."""

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Predicted probabilities outside [0, 1].")

    brier = brier_score_loss(y_true, probabilities)

    # Equal-width probability bins.
    edges = np.linspace(0, 1, N_BINS + 1)
    bin_indices = np.digitize(probabilities, edges[1:-1])

    bin_results = []
    ece = 0.0

    for index in range(N_BINS):
        mask = bin_indices == index
        count = int(mask.sum())

        if count:
            mean_prediction = float(probabilities[mask].mean())
            observed_frequency = float(y_true[mask].mean())

            ece += (
                count / len(y_true)
                * abs(mean_prediction - observed_frequency)
            )
        else:
            mean_prediction = np.nan
            observed_frequency = np.nan

        bin_results.append({
            "bin": index,
            "bin_lower": edges[index],
            "bin_upper": edges[index + 1],
            "count": count,
            "mean_predicted_probability": mean_prediction,
            "observed_positive_rate": observed_frequency,
        })

    return float(brier), float(ece), bin_results


def main():
    """Evaluate probability calibration for all existing models."""

    OUTPUT.mkdir(parents=True, exist_ok=True)

    results = []
    reliability_rows = []

    # Ignore non-critical parameter warnings from the LightGBM fork.
    warnings.filterwarnings(
        "ignore", message=".*unrecognized parameter.*"
    )

    for seed in SEEDS:
        test_path = DATA / f"seed_{seed}" / "covtype.test"

        # Preserve the LIBSVM feature indexing used during training.
        X_test, y_test = load_svmlight_file(
            str(test_path),
            zero_based=True,
            n_features=55,
        )

        if len(y_test) != 116203:
            raise ValueError(f"Unexpected test size for seed {seed}.")

        if not np.isin(y_test, [0, 1]).all():
            raise ValueError("Expected binary labels.")

        for trees, depth in MODEL_SIZES:
            for variant, fp, tp in VARIANTS:
                path = model_path(
                    seed, trees, depth, variant, fp, tp
                )

                if not path.is_file():
                    raise FileNotFoundError(path)

                booster = lgb.Booster(model_file=str(path))

                if booster.num_feature() != X_test.shape[1]:
                    raise ValueError(f"Feature mismatch: {path}")

                probabilities = booster.predict(
                    X_test, num_threads=8
                )

                if len(probabilities) != len(y_test):
                    raise ValueError(f"Prediction count mismatch: {path}")

                brier, ece, bins = calculate_calibration(
                    y_test, probabilities
                )

                common = {
                    "seed": seed,
                    "model": "LightGBM" if variant == "LightGBM" else "ToaD",
                    "variant": variant,
                    "max_trees": trees,
                    "max_depth": depth,
                    "tinygbdt_penalty_feature": fp,
                    "tinygbdt_penalty_split": tp,
                    "tinygbdt_forestsize": (
                        0 if variant == "LightGBM" else 6400000
                    ),
                }

                results.append({
                    **common,
                    "n_test": len(y_test),
                    "brier_score": brier,
                    "ece": ece,
                    "accuracy": accuracy_score(
                        y_test, probabilities >= 0.5
                    ),
                    "roc_auc": roc_auc_score(
                        y_test, probabilities
                    ),
                })

                for item in bins:
                    reliability_rows.append({
                        **common,
                        **item,
                    })

                print(
                    f"Seed {seed} | {trees} trees | {variant} "
                    f"| Brier={brier:.5f} | ECE={ece:.5f}"
                )

    results_df = pd.DataFrame(results)
    reliability_df = pd.DataFrame(reliability_rows)

    if len(results_df) != 75:
        raise ValueError("Expected 75 calibration results.")

    if len(reliability_df) != 750:
        raise ValueError("Expected 750 reliability bin results.")

    if results_df["brier_score"].isna().any():
        raise ValueError("Missing Brier scores.")

    if results_df["ece"].isna().any():
        raise ValueError("Missing ECE values.")

    if not results_df["brier_score"].between(0, 1).all():
        raise ValueError("Invalid Brier scores.")

    if not results_df["ece"].between(0, 1).all():
        raise ValueError("Invalid ECE values.")

    results_df.to_csv(
        OUTPUT / "covtype_calibration_combined.csv",
        index=False,
    )

    reliability_df.to_csv(
        OUTPUT / "covtype_reliability_bins.csv",
        index=False,
    )

    print("\nCalibration completed successfully.")
    print("Evaluated models:", len(results_df))
    print("Reliability bin rows:", len(reliability_df))
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
