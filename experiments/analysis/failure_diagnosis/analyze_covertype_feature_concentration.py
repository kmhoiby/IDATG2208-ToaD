# AI assistance (ChatGPT):
# Assisted with model structure traversal and analysis of feature and
# threshold concentration.
# See the AI declaration in the report appendix.

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
ANALYSIS_RESULTS = ROOT / "analysis" / "results"

DATASET = "covtype"
SEEDS = [42, 43, 44, 45, 46]

MODEL_SIZES = [
    (32, 2),
    (128, 4),
    (256, 8),
]

MODEL_VARIANTS = [
    ("LightGBM", 0, 0, 0),
    ("ToaD", 0, 0, 6400000),
    ("ToaD", 16.0, 0, 6400000),
    ("ToaD", 0, 0.25, 6400000),
    ("ToaD", 16.0, 0.25, 6400000),
]

FEATURE_NAMES = {
    1: "Elevation",
    2: "Aspect",
    3: "Slope",
    4: "Horizontal_Distance_To_Hydrology",
    5: "Vertical_Distance_To_Hydrology",
    6: "Horizontal_Distance_To_Roadways",
    7: "Hillshade_9am",
    8: "Hillshade_Noon",
    9: "Hillshade_3pm",
    10: "Horizontal_Distance_To_Fire_Points",
}

FEATURE_NAMES.update({
    i + 11: f"Wilderness_Area_{i + 1}"
    for i in range(4)
})

FEATURE_NAMES.update({
    i + 15: f"Soil_Type_{i + 1}"
    for i in range(40)
})


def get_model_path(seed, tree, depth, model, fp, tp, ms):
    """Return the path to an existing regression model."""

    directory = MODELS / f"seed_{seed}"

    if model == "LightGBM":
        directory = directory / f"{DATASET}-baseline"

        filename = (
            f"data-{DATASET}-baseline"
            f"-tree-{tree}-depth-{depth}.txt"
        )

    else:
        directory = directory / DATASET

        filename = (
            f"data-{DATASET}ms-{ms}"
            f"-fp-{fp}-tp-{tp}"
            f"-tree-{tree}-depth-{depth}.txt"
        )

    path = directory / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def collect_splits(node, splits):
    """Recursively collect split information from a tree."""

    if "split_index" not in node:
        return

    splits.append({
        "feature": int(node["split_feature"]),
        "threshold": float(node["threshold"]),
        "gain": float(node["split_gain"]),
    })

    collect_splits(node["left_child"], splits)
    collect_splits(node["right_child"], splits)


def analyze_model(model_path):
    """Calculate feature and threshold concentration metrics."""

    booster = lgb.Booster(model_file=str(model_path))

    if booster.num_feature() != 55:
        raise ValueError(
            f"Unexpected feature count: {model_path}"
        )

    model_dump = booster.dump_model()

    splits = []

    for tree in model_dump["tree_info"]:
        collect_splits(tree["tree_structure"], splits)

    if not splits:
        raise ValueError(f"No splits found: {model_path}")

    df = pd.DataFrame(splits)

    # Feature zero is an unused LIBSVM column.
    if not df["feature"].isin(FEATURE_NAMES).all():
        raise ValueError(
            f"Unexpected split feature: {model_path}"
        )

    total_splits = len(df)

    # Count unique feature-threshold combinations.
    unique_pairs = len(
        df[["feature", "threshold"]].drop_duplicates()
    )

    threshold_reuse_rate = (
        1 - unique_pairs / total_splits
    )

    # Calculate feature importance from split frequency.
    split_counts = (
        df.groupby("feature")
        .size()
        .reindex(FEATURE_NAMES.keys(), fill_value=0)
    )

    split_shares = split_counts / total_splits

    # Calculate feature importance from split gain.
    gain_values = (
        df.groupby("feature")["gain"]
        .sum()
        .reindex(FEATURE_NAMES.keys(), fill_value=0)
    )

    total_gain = gain_values.sum()

    if total_gain <= 0:
        raise ValueError(
            f"Invalid total split gain: {model_path}"
        )

    gain_shares = gain_values / total_gain

    # Calculate feature concentration.
    feature_hhi = (split_shares ** 2).sum()

    top_split_feature = int(split_shares.idxmax())
    top_gain_feature = int(gain_shares.idxmax())

    # Cross-check split counts against LightGBM.
    builtin_counts = booster.feature_importance(
        importance_type="split"
    )

    if builtin_counts[0] != 0:
        raise ValueError("Unexpected use of feature zero.")

    if not np.array_equal(
        split_counts.to_numpy(),
        builtin_counts[1:],
    ):
        raise ValueError(
            f"Split importance mismatch: {model_path}"
        )

    metrics = {
        "actual_trees": booster.num_trees(),
        "total_splits": total_splits,
        "used_features": int((split_counts > 0).sum()),
        "unique_feature_threshold_pairs": unique_pairs,
        "threshold_reuse_rate": threshold_reuse_rate,
        "feature_hhi": feature_hhi,
        "top_split_feature": FEATURE_NAMES[top_split_feature],
        "top_feature_split_share": split_shares.max(),
        "top_gain_feature": FEATURE_NAMES[top_gain_feature],
        "top_feature_gain_share": gain_shares.max(),
    }

    # Retain individual feature importance values.
    feature_metrics = []

    for index, name in FEATURE_NAMES.items():
        feature_metrics.append({
            "feature_index": index,
            "feature_name": name,
            "split_count": int(split_counts[index]),
            "split_share": split_shares[index],
            "gain": gain_values[index],
            "gain_share": gain_shares[index],
        })

    return metrics, feature_metrics


def main():
    """Analyze feature concentration across all selected models."""

    results = []
    feature_results = []

    for seed in SEEDS:
        for tree, depth in MODEL_SIZES:
            for model, fp, tp, ms in MODEL_VARIANTS:

                model_path = get_model_path(
                    seed, tree, depth, model, fp, tp, ms
                )

                configuration = {
                    "seed": seed,
                    "model": model,
                    "max_trees": tree,
                    "max_depth": depth,
                    "tinygbdt_penalty_feature": fp,
                    "tinygbdt_penalty_split": tp,
                    "tinygbdt_forestsize": ms,
                }

                metrics, feature_metrics = analyze_model(
                    model_path
                )

                results.append({
                    **configuration,
                    **metrics,
                })

                for feature in feature_metrics:
                    feature_results.append({
                        **configuration,
                        **feature,
                    })

        print(f"Seed {seed}: 15 models analyzed.")

    summary = pd.DataFrame(results)
    details = pd.DataFrame(feature_results)

    # Validate the expected number of results.
    if len(summary) != 75:
        raise ValueError("Expected 75 model configurations.")

    if len(details) != 4050:
        raise ValueError("Expected 4050 feature-level rows.")

    if not summary["used_features"].between(1, 54).all():
        raise ValueError("Invalid number of used features.")

    if not summary["feature_hhi"].between(
    1 / 54 - 1e-12, 1 + 1e-12
    ).all():
        raise ValueError("Invalid feature concentration.")

    if not summary["threshold_reuse_rate"].between(0, 1).all():
        raise ValueError("Invalid threshold reuse rate.")

    # Verify normalized feature importance values.
    keys = [
        "seed",
        "model",
        "max_trees",
        "max_depth",
        "tinygbdt_penalty_feature",
        "tinygbdt_penalty_split",
        "tinygbdt_forestsize",
    ]

    if summary.duplicated(keys).any():
        raise ValueError("Duplicate model configurations.")

    if details.duplicated(keys + ["feature_index"]).any():
        raise ValueError("Duplicate feature configurations.")

    shares = details.groupby(keys)[
        ["split_share", "gain_share"]
    ].sum()

    if not np.allclose(shares.to_numpy(), 1.0):
        raise ValueError("Invalid feature importance shares.")

    # Create the dataset-specific failure diagnosis output directory.
    output_dir = ANALYSIS_RESULTS / DATASET / "failure_diagnosis"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = (
        output_dir / f"{DATASET}_feature_concentration.csv"
    )

    details_path = (
        output_dir / f"{DATASET}_feature_importance.csv"
    )

    summary.to_csv(summary_path, index=False)
    details.to_csv(details_path, index=False)

    print("\nFeature concentration analysis completed.")
    print(f"Models analyzed: {len(summary)}")
    print(f"Feature-level rows: {len(details)}")

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {details_path}")

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
