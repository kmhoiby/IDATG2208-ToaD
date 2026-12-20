# AI assistance (ChatGPT):
# Assisted with diagnostic validation of quantile model memory estimates.
# See the AI declaration in the report appendix.

import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "experiments/models/uncertainty"


def main():
    """Compare logged leaf memory with saved leaf values."""

    results = []

    for seed in range(42, 47):
        directory = (
            MODEL_DIR / f"seed_{seed}" / "california_housing"
        )

        for model_path in sorted(directory.glob("*.txt")):
            model_content = model_path.read_text(encoding="utf-8")

            log_path = model_path.with_suffix(".out")
            log_content = log_path.read_text(encoding="utf-8")

            # Count the leaves in the saved model.
            leaf_counts = re.findall(
                r"^num_leaves=\s*(\d+)",
                model_content,
                re.MULTILINE,
            )

            if not leaf_counts:
                raise ValueError(f"No leaves found: {model_path}")

            total_leaves = sum(map(int, leaf_counts))

            # Extract the final leaf values from every tree.
            leaf_lines = re.findall(
                r"^leaf_value=([^\r\n]+)",
                model_content,
                re.MULTILINE,
            )

            leaf_values = [
                float(value)
                for line in leaf_lines
                for value in line.split()
            ]

            if len(leaf_values) != total_leaves:
                raise ValueError(
                    f"Incorrect leaf count: {model_path}"
                )

            if not np.isfinite(leaf_values).all():
                raise ValueError(
                    f"Non-finite leaf values: {model_path}"
                )

            # Count unique values using double precision.
            unique_leaves = len(set(leaf_values))

            # Estimate leaf storage using the final saved values.
            expected_bits = unique_leaves * 32

            # Extract the final reported leaf memory.
            matches = re.findall(
                r"Bits Feature float leaves:\s*(\d+)",
                log_content,
            )

            if not matches:
                raise ValueError(
                    f"No leaf memory found: {log_path}"
                )

            logged_bits = int(matches[-1])

            if logged_bits % 32 != 0:
                raise ValueError(
                    f"Invalid leaf memory: {log_path}"
                )

            results.append({
                "seed": seed,
                "model": model_path.name,
                "quantile": model_path.stem.split("-")[-1],
                "total_leaves": total_leaves,
                "unique_saved_leaves": unique_leaves,
                "unique_logged_leaves": logged_bits // 32,
                "expected_leaf_bits": expected_bits,
                "logged_leaf_bits": logged_bits,
                "difference_bits": logged_bits - expected_bits,
            })

    df = pd.DataFrame(results)

    if len(df) != 180:
        raise ValueError(f"Expected 180 models, found {len(df)}.")

    # Identify differences between logged and saved leaf storage.
    mismatches = df[df["difference_bits"] != 0]

    print(f"Models checked: {len(df)}")
    print(f"Matching leaf memory: {len(df) - len(mismatches)}")
    print(f"Memory mismatches: {len(mismatches)}")

    print("\nSummary by quantile:")

    for quantile, group in df.groupby("quantile"):
        differences = group["difference_bits"]

        print(f"\nQuantile: {quantile}")
        print(f"Models: {len(group)}")
        print(f"Mismatches: {(differences != 0).sum()}")
        print(f"Mean difference: {differences.mean():.2f} bits")
        print(f"Minimum difference: {differences.min()} bits")
        print(f"Maximum difference: {differences.max()} bits")

    print("\nFirst 10 mismatches:")

    if mismatches.empty:
        print("None")
    else:
        print(mismatches.head(10).to_string(index=False))

    # Save the complete diagnostic results.
    output = (
        ROOT
        / "experiments"
        / "analysis"
        / "results"
        / "california_housing"
        / "uncertainty"
        / "quantile_leaf_memory_diagnostic.csv"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print(f"\nSaved diagnostic results to:\n{output}")


if __name__ == "__main__":
    main()
