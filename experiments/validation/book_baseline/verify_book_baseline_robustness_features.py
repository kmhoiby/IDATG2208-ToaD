# AI assistance (ChatGPT):
# Assisted with validation of feature ranking, selected feature subsets and
# reference models.
# See the AI declaration in the report appendix.

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_svmlight_file


ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "experiments" / "data" / "book_baseline" / "robustness"
MODELS = ROOT / "experiments" / "models" / "book_baseline" / "robustness"

DATASET = "california_housing"
SEEDS = [42, 43, 44, 45, 46]

SCENARIOS = {
    "noise_features_4": (12, 16512),
    "noise_features_8": (16, 16512),
    "noise_features_16": (24, 16512),
    "label_noise_10": (8, 16512),
    "label_noise_20": (8, 16512),
    "training_subset_10": (8, 1651),
    "training_subset_25": (8, 4128),
    "training_subset_50": (8, 8256),
    "distribution_shift_control": (8, 7000),
    "distribution_shift_shift": (8, 7000),
}

SHIFT_TEST_COUNTS = {
    42: 2398,
    43: 2411,
    44: 2349,
    45: 2335,
    46: 2330,
}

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

DATA_SUFFIXES = [
    "train",
    "valid",
    "full_train",
    "test",
]

N_SELECTED_FEATURES = 6


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def load_data(path, n_features):
    """Load data using the original feature indexing."""

    X, y = load_svmlight_file(
        str(path),
        zero_based=False,
        n_features=n_features,
    )

    X = X.toarray()

    require(
        np.isfinite(X).all() and np.isfinite(y).all(),
        f"Non-finite values in {path}",
    )

    return X, y


def get_parameter(model_text, name):
    """Extract a stored LightGBM model parameter."""

    pattern = rf"^\[{re.escape(name)}:\s*([^\]]*)\]"

    match = re.search(
        pattern,
        model_text,
        flags=re.MULTILINE,
    )

    require(
        match is not None,
        f"Missing model parameter: {name}",
    )

    return match.group(1).strip()


def verify_reference_model(
    model_dir,
    input_dir,
    n_features,
    n_inner_train,
    seed,
):
    """Validate the reference model and extract gain importance."""

    model_path = model_dir / "reference.txt"
    log_path = model_dir / "reference.out"

    model_text = model_path.read_text(encoding="utf-8")
    log_text = log_path.read_text(encoding="utf-8")

    require(
        "Finished training" in log_text,
        "Reference training did not finish",
    )

    # Verify the stored training parameters.
    expected_parameters = {
        "objective": "regression",
        "num_iterations": 128,
        "max_depth": 4,
        "learning_rate": 0.1,
        "early_stopping_round": 0,
        "saved_feature_importance_type": 1,
        "tinygbdt_penalty_feature": 0,
        "tinygbdt_penalty_split": 0,
        "tinygbdt_forestsize": 0,
        "seed": seed,
        "num_threads": 8,
    }

    for name, expected in expected_parameters.items():

        actual = get_parameter(model_text, name)

        if isinstance(expected, str):
            require(
                actual == expected,
                f"Incorrect parameter: {name}",
            )
        else:
            require(
                np.isclose(
                    float(actual),
                    expected,
                    rtol=1e-12,
                    atol=1e-12,
                ),
                f"Incorrect parameter: {name}",
            )

    # Verify that only the inner training dataset was used.
    expected_path = (
        input_dir / f"{DATASET}.train"
    ).relative_to(ROOT / "experiments").as_posix()

    actual_path = get_parameter(
        model_text,
        "data",
    ).replace("\\", "/")

    require(
        actual_path == expected_path,
        "Incorrect reference training dataset",
    )

    require(
        get_parameter(model_text, "valid") == "",
        "Reference model used validation data",
    )

    require(
        f"Number of data points in the train set: {n_inner_train},"
        in log_text,
        "Incorrect reference training sample count",
    )

    model = lgb.Booster(model_file=str(model_path))

    require(
        model.num_feature() == n_features + 1,
        "Incorrect reference feature count",
    )

    actual_trees = model.num_trees()

    require(
        1 <= actual_trees <= 128,
        "Incorrect reference tree count",
    )

    if actual_trees < 128:
        require(
            "Stopped training because there are no more leaves"
            in log_text,
            "Unexpected reduction in reference trees",
        )

    # Remove the unused LIBSVM feature column.
    gain = model.feature_importance(
        importance_type="gain"
    )

    require(
        gain[0] == 0,
        "Unused feature has non-zero importance",
    )

    gain = gain[1:]

    require(
        np.isfinite(gain).all()
        and np.all(gain >= 0)
        and gain.sum() > 0,
        "Invalid gain importance",
    )

    print("Reference model parameters: PASS")
    print("Reference training dataset: PASS")

    return gain, actual_trees


def verify_features(scenario, seed):
    """Validate feature selection for one scenario and seed."""

    n_features, n_train = SCENARIOS[scenario]

    n_valid = int(np.ceil(n_train * 0.2))
    n_inner_train = n_train - n_valid

    n_test = (
        SHIFT_TEST_COUNTS[seed]
        if scenario.startswith("distribution_shift")
        else 4128
    )

    input_dir = DATA / scenario / f"seed_{seed}"
    output_dir = input_dir / "features_6"

    model_dir = (
        MODELS
        / scenario
        / f"seed_{seed}"
        / "feature_ranking"
    )

    gain, actual_trees = verify_reference_model(
        model_dir,
        input_dir,
        n_features,
        n_inner_train,
        seed,
    )

    feature_names = FEATURE_NAMES + [
        f"Noise_{i + 1}"
        for i in range(n_features - len(FEATURE_NAMES))
    ]

    # Independently reproduce the gain-based ranking.
    ranked_indices = sorted(
        range(n_features),
        key=lambda index: (-gain[index], index),
    )

    selected_indices = sorted(
        ranked_indices[:N_SELECTED_FEATURES]
    )

    selected_names = [
        feature_names[index]
        for index in selected_indices
    ]

    metadata = json.loads(
        (output_dir / "selected_features.json").read_text(
            encoding="utf-8"
        )
    )

    # Verify the feature selection metadata.
    expected_metadata = {
        "dataset": DATASET,
        "scenario": scenario,
        "seed": seed,
        "importance_type": "gain",
        "n_input_features": n_features,
        "n_selected_features": N_SELECTED_FEATURES,
        "reference_actual_trees": actual_trees,
        "selected_feature_indices": selected_indices,
        "selected_feature_names": selected_names,
        "n_selected_noise_features": sum(
            index >= len(FEATURE_NAMES)
            for index in selected_indices
        ),
    }

    for key, expected in expected_metadata.items():
        require(
            metadata[key] == expected,
            f"Incorrect metadata: {key}",
        )

    retained_gain = float(
        gain[selected_indices].sum() / gain.sum()
    )

    require(
        np.isclose(
            metadata["retained_gain_share"],
            retained_gain,
            rtol=1e-12,
            atol=1e-12,
        ),
        "Incorrect retained gain share",
    )

    print("Selected feature metadata: PASS")

    # Verify the complete feature ranking.
    ranking = metadata["feature_ranking"]

    require(
        len(ranking) == n_features,
        "Incomplete feature ranking",
    )

    for rank, index in enumerate(ranked_indices, start=1):

        entry = ranking[rank - 1]

        require(
            entry["rank"] == rank
            and entry["original_index"] == index
            and entry["feature_name"] == feature_names[index],
            "Incorrect feature ranking",
        )

        require(
            np.isclose(
                entry["gain"],
                gain[index],
                rtol=1e-12,
                atol=1e-12,
            ),
            "Incorrect feature gain",
        )

        require(
            np.isclose(
                entry["gain_share"],
                gain[index] / gain.sum(),
                rtol=1e-12,
                atol=1e-12,
            ),
            "Incorrect feature gain share",
        )

    print("Independent feature ranking: PASS")

    expected_counts = {
        "train": n_inner_train,
        "valid": n_valid,
        "full_train": n_train,
        "test": n_test,
    }

    # Verify every selected dataset against its source.
    for suffix in DATA_SUFFIXES:

        X_original, y_original = load_data(
            input_dir / f"{DATASET}.{suffix}",
            n_features,
        )

        X_selected, y_selected = load_data(
            output_dir / f"{DATASET}.{suffix}",
            N_SELECTED_FEATURES,
        )

        n_samples = expected_counts[suffix]

        require(
            X_original.shape == (n_samples, n_features),
            f"Incorrect original dimensions: {suffix}",
        )

        require(
            X_selected.shape == (
                n_samples,
                N_SELECTED_FEATURES,
            ),
            f"Incorrect selected dimensions: {suffix}",
        )

        require(
            np.array_equal(
                X_selected,
                X_original[:, selected_indices],
            ),
            f"Incorrect selected feature values: {suffix}",
        )

        require(
            np.array_equal(y_selected, y_original),
            f"Modified targets: {suffix}",
        )

        print(f"{suffix}: Exact feature and target equality: PASS")

    print(f"Selected features: {', '.join(selected_names)}")
    print(f"Retained gain share: {100 * retained_gain:.4f}%")
    print(
        f"Selected noise features: "
        f"{metadata['n_selected_noise_features']}"
    )

    print(f"Scenario {scenario}, seed {seed}: PASS")


def main():

    parser = argparse.ArgumentParser(
        description="Validate book-based robustness feature selection"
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
        default=42,
    )

    args = parser.parse_args()

    verify_features(args.scenario, args.seed)


if __name__ == "__main__":
    main()
