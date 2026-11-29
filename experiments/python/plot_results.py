
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_results(dataset):
    result_dir = (
        Path(__file__).resolve().parents[1]
        / "results"
        / dataset
    )

    df = pd.read_csv(result_dir / "task_e_results.csv")

    # Convert bits to KiB
    df["memory_kib"] = df["memory_bits"] / (8 * 1024)

    # Separate LightGBM and ToaD models
    baseline = df[df["model"] == "LightGBM"]
    toad = df[df["model"] == "ToaD"]

    # Create scatter plot
    plt.figure(figsize=(8, 5))

    plt.scatter(
        toad["memory_kib"],
        toad["rmse"],
        label="ToaD",
        alpha=0.5,
        s=20
    )

    plt.scatter(
        baseline["memory_kib"],
        baseline["rmse"],
        label="LightGBM",
        marker="x",
        s=60
    )

    plt.xscale("log")
    plt.xlabel("Model memory (KiB)")
    plt.ylabel("Test RMSE")
    plt.title(dataset.replace("_", " ").title())
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()

    # Save plot
    output_path = result_dir / "rmse_vs_memory.png"
    plt.savefig(output_path, dpi=300)

    print(f"Plot saved to {output_path}")

    plt.show()
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()

    plot_results(args.dataset)
