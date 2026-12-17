"""Plot per-cluster object-size distributions for all six study clusters.

Reads the per-cluster label CSVs already produced by generate_real_labels.py
(each row's object_size is the size of the object at that admission
decision -- see docs/decision_log.md Finding 47 for how these numbers
were first computed by hand with awk). Renders one bar panel per
cluster rather than one combined clustered-bar chart, since cluster10's
100%-in-one-bin spike visually swamps the other clusters when they
share a single set of grouped bars.

Run from the repository root:

    python scripts/plot_cluster_sizes.py

Inputs:
    results/real_trace/cluster3_horizon500.csv
    results/real_trace/cluster10_horizon500_budget.csv
    results/real_trace/cluster45_horizon500.csv
    results/real_trace/cluster49_horizon500.csv
    results/real_trace/cluster50_horizon500.csv
    results/real_trace/cluster53_horizon500.csv

Outputs:
    results/figures/cluster_size_distribution.png
    results/figures/cluster_size_distribution.pdf
    reports/figures/cluster_size_distribution.png
    reports/figures/cluster_size_distribution.pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CLUSTERS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
    "cluster49": Path("results/real_trace/cluster49_horizon500.csv"),
    "cluster50": Path("results/real_trace/cluster50_horizon500.csv"),
    "cluster53": Path("results/real_trace/cluster53_horizon500.csv"),
}

OUTPUT_DIRS = [Path("results/figures"), Path("reports/figures")]

# Same palette family as scripts/make_figures.py, so the dataset slide
# reads as part of the same visual language as the rest of the deck.
COLORS = {
    "cluster3": "#2674A5",
    "cluster10": "#E69F00",
    "cluster45": "#009E73",
    "cluster49": "#CC79A7",
    "cluster50": "#56B4E9",
    "cluster53": "#D55E00",
}

BIN_EDGES = [0, 25, 50, 100, 200, 500, 1000, 2000, float("inf")]
BIN_LABELS = [
    "<25B", "25-50B", "50-100B", "100-200B",
    "200-500B", "500-1000B", "1000-2000B", ">=2000B",
]

sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)


def bin_percentages(csv_path: Path) -> pd.Series:
    sizes = pd.read_csv(csv_path, usecols=["object_size"])["object_size"]
    binned = pd.cut(sizes, bins=BIN_EDGES, labels=BIN_LABELS, right=False)
    return binned.value_counts(normalize=True).reindex(BIN_LABELS).fillna(0) * 100


def main():
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2), sharey=True)
    axes = axes.flatten()

    for ax, (cluster, path) in zip(axes, CLUSTERS.items()):
        pct = bin_percentages(path)

        bars = ax.bar(
            BIN_LABELS,
            pct.values,
            color=COLORS[cluster],
            width=0.65,
        )

        for bar, value in zip(bars, pct.values):
            if value > 0.5:
                ax.annotate(
                    f"{value:.0f}%",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_title(cluster, fontweight="bold")
        ax.set_xlabel("Object size")
        ax.tick_params(axis="x", rotation=45)
        sns.despine(ax=ax)

    axes[0].set_ylabel("Share of labeled rows (%)")
    axes[3].set_ylabel("Share of labeled rows (%)")
    axes[0].set_ylim(0, 105)

    fig.suptitle("Object-size distribution by cluster", fontsize=13, fontweight="bold")
    fig.tight_layout()

    for output_dir in OUTPUT_DIRS:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / "cluster_size_distribution.png", dpi=300, bbox_inches="tight")
        fig.savefig(output_dir / "cluster_size_distribution.pdf", bbox_inches="tight")

    plt.close(fig)
    print("Saved cluster_size_distribution.{png,pdf} to results/figures/ and reports/figures/")


if __name__ == "__main__":
    main()
