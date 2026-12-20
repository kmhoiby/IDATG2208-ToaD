# AI assistance (ChatGPT):
# Assisted with visualisation of probability calibration and reliability
# diagrams.
# See the AI declaration in the report appendix.


from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/covtype/uncertainty/covtype_reliability_bins.csv"
OUTPUT = ROOT / "figures/covtype/uncertainty"

STYLES = {
    "LightGBM": ("#333333", "x", "--"),
    "ToaD (no penalties)": ("#0072B2", "o", ":"),
    "ToaD (FP only)": ("#009E73", "s", "-"),
    "ToaD (TP only)": ("#E69F00", "^", "-."),
    "ToaD (FP + TP)": ("#CC79A7", "D", "--"),
}

def main():
    data = pd.read_csv(INPUT)
    if len(data) != 750:
        raise ValueError("Expected 750 reliability-bin rows.")

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.5), sharex=True, sharey=True
    )

    for ax, (trees, name) in zip(
        axes, [(32, "Small"), (128, "Medium"), (256, "Large")]
    ):
        subset = data[data["max_trees"] == trees].copy()

        for variant, (color, marker, linestyle) in STYLES.items():
            rows = subset[subset["variant"] == variant].copy()

            rows["weighted_pred"] = (
                rows["count"] * rows["mean_predicted_probability"]
            )
            rows["weighted_obs"] = (
                rows["count"] * rows["observed_positive_rate"]
            )

            grouped = rows.groupby("bin", as_index=False)[
                ["count", "weighted_pred", "weighted_obs"]
            ].sum()
            grouped = grouped[grouped["count"] > 0]

            x = grouped["weighted_pred"] / grouped["count"]
            y = grouped["weighted_obs"] / grouped["count"]

            ax.plot(
                x, y, color=color, marker=marker,
                linestyle=linestyle, label=variant, markersize=4
            )

        ax.plot(
            [0, 1], [0, 1], "k:",
            alpha=0.5, label="Perfect calibration"
        )
        ax.set_title(name)
        ax.set_xlabel("Mean predicted probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Observed positive frequency")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center",
        ncol=3, frameon=False
    )

    fig.suptitle("Covertype: Reliability Diagrams")
    fig.tight_layout(rect=[0, 0.16, 1, 0.94])

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf"]:
        fig.savefig(
            OUTPUT / f"reliability_diagrams.{extension}",
            dpi=300, bbox_inches="tight"
        )

    plt.close(fig)
    print("Reliability diagrams generated successfully.")

if __name__ == "__main__":
    main()
