# AI assistance (ChatGPT):
# Assisted with comparison of textbook-based compression with LightGBM and
# ToaD.
# See the AI declaration in the report appendix.

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATASET = "california_housing"
SEEDS = {42, 43, 44, 45, 46}

RESULTS = ROOT / "results" / DATASET

BASELINE_RESULTS = RESULTS / "baseline"
BOOK_RESULTS = RESULTS / "book_baseline"

ORIGINAL_PATH = (
    BASELINE_RESULTS / f"{DATASET}_combined.csv"
)

BOOK_PATH = (
    BOOK_RESULTS / f"{DATASET}_book_baseline_combined.csv"
)

OUTPUT_PATH = (
    BOOK_RESULTS / f"{DATASET}_book_baseline_comparison.csv"
)

ORIGINAL_KEYS = [
    "model",
    "max_trees",
    "max_depth",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
]

BOOK_KEYS = [
    "model",
    "learning_rate",
    "max_trees",
    "max_depth",
    "n_selected_features",
    "tinygbdt_penalty_feature",
    "tinygbdt_penalty_split",
    "tinygbdt_forestsize",
]


def require(condition, message):
    """Raise an exception if a validation check fails."""

    if not condition:
        raise ValueError(message)


def validate_results(df, keys, expected_rows):
    """Validate the results before aggregation."""

    require(
        len(df) == expected_rows,
        f"Expected {expected_rows} rows, found {len(df)}",
    )

    require(
        set(df["seed"]) == SEEDS,
        "Incorrect seed values",
    )

    require(
        not df.duplicated(["seed"] + keys).any(),
        "Duplicate configurations",
    )

    require(
        df.groupby(keys)["seed"].nunique().eq(len(SEEDS)).all(),
        "Missing seeds for one or more configurations",
    )

    require(
        np.isfinite(
            df[["rmse", "r2", "memory_bits"]].to_numpy()
        ).all(),
        "Non-finite evaluation metrics",
    )

    require(
        df["memory_bits"].gt(0).all(),
        "Invalid model memory",
    )

    require(
        df["rmse"].ge(0).all(),
        "Invalid RMSE values",
    )


def aggregate_original_results(df):
    """Aggregate the original LightGBM and ToaD results."""

    summary = (
        df.groupby(ORIGINAL_KEYS)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            mean_memory_bits=("memory_bits", "mean"),
            std_memory_bits=("memory_bits", "std"),
        )
        .reset_index()
    )

    # The original experiments use a fixed learning rate.
    summary["learning_rate"] = 0.1

    # All original models have access to all eight input features.
    summary["n_selected_features"] = 8

    # Validation-based iteration selection was not performed.
    summary["mean_validation_rmse"] = np.nan
    summary["mean_best_iteration"] = np.nan
    summary["mean_actual_trees"] = np.nan

    return summary


def aggregate_book_results(df):
    """Aggregate the book-based baseline results."""

    return (
        df.groupby(BOOK_KEYS)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            mean_memory_bits=("memory_bits", "mean"),
            std_memory_bits=("memory_bits", "std"),
            mean_validation_rmse=("validation_rmse", "mean"),
            mean_best_iteration=("best_iteration", "mean"),
            mean_actual_trees=("actual_trees", "mean"),
        )
        .reset_index()
    )


def print_summary(summary):
    """Print descriptive comparisons between model families."""

    columns = [
        "model",
        "learning_rate",
        "max_trees",
        "max_depth",
        "n_selected_features",
        "tinygbdt_penalty_feature",
        "tinygbdt_penalty_split",
        "mean_rmse",
        "std_rmse",
        "mean_memory_kib",
    ]

    print("\nConfigurations per model family:")
    print(summary.groupby("model").size())

    print("\nLowest mean test RMSE per model family:")

    for model, group in summary.groupby("model"):
        print(f"\n{model}")
        print(
            group.nsmallest(1, "mean_rmse")[columns]
            .to_string(index=False)
        )

    book = summary[
        summary["model"] == "Book baseline"
    ]

    best_book = book.nsmallest(
        1, "mean_validation_rmse"
    ).iloc[0]

    print("\nBook baseline selected by mean validation RMSE:")
    print(best_book[columns].to_string())

    # Compare descriptive performance at common memory budgets.
    budgets = [16, 32, 64, 128, 256, 512]

    print("\nLowest mean test RMSE within each memory budget:")

    rows = []

    for budget in budgets:
        for model, group in summary.groupby("model"):

            eligible = group[
                group["mean_memory_kib"] <= budget
            ]

            if eligible.empty:
                rows.append({
                    "budget_kib": budget,
                    "model": model,
                    "mean_rmse": np.nan,
                    "memory_kib": np.nan,
                })
                continue

            best = eligible.nsmallest(
                1, "mean_rmse"
            ).iloc[0]

            rows.append({
                "budget_kib": budget,
                "model": model,
                "mean_rmse": best["mean_rmse"],
                "memory_kib": best["mean_memory_kib"],
            })

    budget_summary = pd.DataFrame(rows)

    print(
        budget_summary.round(6).to_string(index=False)
    )


def main():

    original = pd.read_csv(ORIGINAL_PATH)
    book = pd.read_csv(BOOK_PATH)

    # Verify the expected model families and result counts.
    require(
        set(original["model"]) == {"LightGBM", "ToaD"},
        "Unexpected original model families",
    )

    require(
        original["model"].value_counts().to_dict()
        == {"LightGBM": 75, "ToaD": 2700},
        "Incorrect original model counts",
    )

    require(
        book["model"].eq("Book baseline").all(),
        "Unexpected book-based model family",
    )

    validate_results(original, ORIGINAL_KEYS, 2775)
    validate_results(book, BOOK_KEYS, 90)

    print("Original results: PASS")
    print("Book baseline results: PASS")

    original_summary = aggregate_original_results(original)
    book_summary = aggregate_book_results(book)

    summary = pd.concat(
        [original_summary, book_summary],
        ignore_index=True,
    )

    # Convert estimated memory from bits to KiB.
    summary["mean_memory_kib"] = (
        summary["mean_memory_bits"] / 8192
    )

    summary["std_memory_kib"] = (
        summary["std_memory_bits"] / 8192
    )

    require(
        len(summary) == 573,
        "Incorrect number of aggregated configurations",
    )

    require(
        summary["n_seeds"].eq(5).all(),
        "Incorrect number of seeds",
    )

    require(
        summary["model"].value_counts().to_dict()
        == {
            "LightGBM": 15,
            "ToaD": 540,
            "Book baseline": 18,
        },
        "Incorrect aggregated model counts",
    )

    summary = summary.sort_values(
        ["model", "mean_memory_bits", "mean_rmse"]
    ).reset_index(drop=True)

    # Ensure that the output directory exists.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save the comparison without modifying the source results.
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    summary.to_csv(temporary_path, index=False)
    temporary_path.replace(OUTPUT_PATH)

    print_summary(summary)

    print(f"\nAggregated configurations: {len(summary)}")
    print(f"Comparison shape: {summary.shape}")
    print(f"Results saved to: {OUTPUT_PATH}")
    print("\nAll comparison checks passed")


if __name__ == "__main__":
    main()
