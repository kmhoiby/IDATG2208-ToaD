
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_results(dataset, seed=42, result_folder=None):
    if result_folder is None:
        result_folder = f"seed_{seed}"

    result_dir = (
        Path(__file__).resolve().parents[1]
        / "results"
        / result_folder
        / dataset
    )

    df = pd.read_csv(result_dir / "results.csv")

    # Select the performance metric for the dataset
    if dataset == "california_housing":
        metric = "rmse"
        ylabel = "Test RMSE"
    elif dataset == "covtype":
        metric = "accuracy"
        ylabel = "Test Accuracy"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Convert bits to KiB
    df["memory_kib"] = df["memory_bits"] / (8 * 1024)

    # Separate LightGBM and ToaD models
    baseline = df[df["model"] == "LightGBM"]
    toad = df[df["model"] == "ToaD"]

    # Create scatter plot
    plt.figure(figsize=(8, 5))

    plt.scatter(
        toad["memory_kib"],
        toad[metric],
        label="ToaD",
        alpha=0.5,
        s=20
    )

    plt.scatter(
        baseline["memory_kib"],
        baseline[metric],
        label="LightGBM",
        marker="x",
        s=60
    )

    plt.xscale("log")
    plt.xlabel("Model memory (KiB)")
    plt.ylabel(ylabel)
    plt.title(f"{dataset.replace('_', ' ').title()} - Seed {seed}")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()

    # Save plot
    output_path = result_dir / f"{metric}_vs_memory.png"
    plt.savefig(output_path, dpi=300)

    print(f"Plot saved to {output_path}")

    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "dataset",
        choices=["california_housing", "covtype"]
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--result_folder",
        type=str,
        default=None
    )

    args = parser.parse_args()

    plot_results(args.dataset, args.seed, args.result_folder)
