# AI assistance (ChatGPT):
# Assisted with analysis of selected features and feature selection under
# perturbations.
# See the AI declaration in the report appendix.

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "book_baseline"
ROBUSTNESS_DATA = DATA / "robustness"
ANALYSIS_RESULTS = ROOT / "analysis" / "results"

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]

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

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def load_metadata(path):
    """Load feature selection metadata."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def collect_results():
    """Collect feature selection results across scenarios and seeds."""

    rows = []

    for seed in SEEDS:

        # Load the corresponding clean feature selection.
        clean_path = (
            DATA
            / f"seed_{seed}"
            / "features_6"
            / "selected_features.json"
        )

        clean_metadata = load_metadata(clean_path)

        clean_features = set(
            clean_metadata["selected_feature_names"]
        )

        if len(clean_features) != 6:
            raise ValueError("Invalid clean feature selection")

        for scenario in SCENARIOS:

            metadata_path = (
                ROBUSTNESS_DATA
                / scenario
                / f"seed_{seed}"
                / "features_6"
                / "selected_features.json"
            )

            metadata = load_metadata(metadata_path)

            if (
                metadata["dataset"] != DATASET
                or metadata["scenario"] != scenario
                or metadata["seed"] != seed
            ):
                raise ValueError("Incorrect metadata identifiers")

            selected_features = set(
                metadata["selected_feature_names"]
            )

            if len(selected_features) != 6:
                raise ValueError("Invalid feature selection")

            # Compare the selected features with the clean experiment.
            shared_features = (
                selected_features & clean_features
            )

            added_features = (
                selected_features - clean_features
            )

            removed_features = (
                clean_features - selected_features
            )

            # Calculate gain assigned to artificial noise features.
            noise_gain_share = sum(
                entry["gain_share"]
                for entry in metadata["feature_ranking"]
                if entry["original_index"] >= len(FEATURE_NAMES)
            )

            n_noise_selected = sum(
                name.startswith("Noise_")
                for name in selected_features
            )

            if (
                n_noise_selected
                != metadata["n_selected_noise_features"]
            ):
                raise ValueError("Incorrect noise feature count")

            retained_gain = metadata["retained_gain_share"]

            if not np.isfinite(retained_gain):
                raise ValueError("Non-finite retained gain share")

            if not 0 < retained_gain <= 1:
                raise ValueError("Invalid retained gain share")

            row = {
                "dataset": DATASET,
                "scenario": scenario,
                "seed": seed,
                "n_input_features": metadata["n_input_features"],
                "n_selected_features": len(selected_features),
                "reference_actual_trees": (
                    metadata["reference_actual_trees"]
                ),
                "selected_features": "|".join(
                    metadata["selected_feature_names"]
                ),
                "clean_selected_features": "|".join(
                    clean_metadata["selected_feature_names"]
                ),
                "n_selected_noise_features": n_noise_selected,
                "noise_gain_share_pct": 100 * noise_gain_share,
                "retained_gain_share_pct": 100 * retained_gain,
                "n_shared_clean_features": len(shared_features),
                "same_as_clean": (
                    selected_features == clean_features
                ),
                "added_features": "|".join(
                    sorted(added_features)
                ),
                "removed_features": "|".join(
                    sorted(removed_features)
                ),
            }

            # Record selection of each original feature.
            for name in FEATURE_NAMES:
                row[f"selected_{name}"] = int(
                    name in selected_features
                )

            rows.append(row)

    results = pd.DataFrame(rows)

    if len(results) != 50:
        raise ValueError("Expected exactly 50 configurations")

    if results.duplicated(["scenario", "seed"]).any():
        raise ValueError("Duplicate configurations")

    return results


def summarize_results(results):
    """Summarize feature selection across the five seeds."""

    summary = results.groupby(
        "scenario",
        sort=False,
    ).agg(
        n_seeds=("seed", "nunique"),
        same_as_clean_count=("same_as_clean", "sum"),
        mean_shared_clean_features=(
            "n_shared_clean_features",
            "mean",
        ),
        total_selected_noise_features=(
            "n_selected_noise_features",
            "sum",
        ),
        mean_noise_gain_pct=(
            "noise_gain_share_pct",
            "mean",
        ),
        mean_retained_gain_pct=(
            "retained_gain_share_pct",
            "mean",
        ),
        std_retained_gain_pct=(
            "retained_gain_share_pct",
            "std",
        ),
    ).reset_index()

    if not (summary["n_seeds"] == 5).all():
        raise ValueError("Missing seeds in scenario summary")

    return summary


def main():

    results = collect_results()
    summary = summarize_results(results)

    # Create the dataset-specific book baseline output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "book_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = (
        output_dir
        / f"{DATASET}_book_baseline_robustness_features.csv"
    )

    summary_path = (
        output_dir
        / f"{DATASET}_book_baseline_robustness_features_summary.csv"
    )

    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nFeature selection summary:")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    # Summarize the irrelevant feature experiments.
    noise_results = results[
        results["scenario"].str.startswith("noise_features")
    ]

    print("\nNoise feature experiments:")
    print(f"Configurations: {len(noise_results)}")

    print(
        "Configurations without selected noise features: "
        f"{(noise_results['n_selected_noise_features'] == 0).sum()}"
        f"/{len(noise_results)}"
    )

    print(
        "Configurations matching clean feature selection: "
        f"{noise_results['same_as_clean'].sum()}"
        f"/{len(noise_results)}"
    )

    # Inspect feature selection frequency by scenario.
    feature_columns = [
        f"selected_{name}"
        for name in FEATURE_NAMES
    ]

    frequency = results.groupby(
        "scenario",
        sort=False,
    )[feature_columns].sum()

    frequency.columns = FEATURE_NAMES

    print("\nFeature selection frequency (out of five seeds):")
    print(frequency.to_string())

    # Report configurations with changed feature selections.
    changed = results.loc[
        ~results["same_as_clean"],
        [
            "scenario",
            "seed",
            "added_features",
            "removed_features",
        ],
    ]

    print("\nChanged feature selections:")

    if changed.empty:
        print("None")
    else:
        print(changed.to_string(index=False))

    print(f"\nResults saved to: {results_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
