
"""Generate publication-ready figures for Checkpoint 1.

Run from the repository root:

    python scripts/make_figures.py

Inputs:
    results/objectives/val/objective_summary.csv
    results/policies/val/summary.csv

Outputs:
    results/figures/*.png
    results/figures/*.pdf

All plotted experimental results are from validation data.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

SPLIT = "val"

OBJECTIVE_CSV = Path(
    f"results/objectives/{SPLIT}/objective_summary.csv"
)
POLICY_CSV = Path(
    f"results/policies/{SPLIT}/summary.csv"
)
OUTPUT_DIR = Path("results/figures")

# Consistent, paper-friendly styling.
sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.25,
)

COLORS = {
    "Constant": "#929292",
    "Shared MLP": "#2674A5",
    "Specialized MLP": "#E69F00",
    "hits": "#2674A5",
    "bytes": "#E69F00",
    "balanced": "#009E73",
}

PREFERENCE_LABELS = {
    "hits": "Hit preference",
    "bytes": "Byte-hit preference",
    "balanced": "Balanced",
}


def save_figure(fig, name):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved {name}.png and {name}.pdf")


def figure_model_comparison():
    """Compare shared and specialized consequence predictors."""

    # Final 1000-epoch validation results.
    data = {
        "Hit benefit": {
            "Constant": 0.5787,
            "Shared MLP": 0.5294,
            "Specialized MLP": 0.5293,
        },
        "Byte-hit benefit": {
            "Constant": 28.8098,
            "Shared MLP": 26.8692,
            "Specialized MLP": 26.8895,
        },
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.5, 3.6),
    )

    for ax, (target, values) in zip(axes, data.items()):
        names = list(values.keys())
        scores = list(values.values())

        colors = [
            COLORS[name]
            for name in names
        ]

        bars = ax.bar(
            names,
            scores,
            color=colors,
            width=0.65,
        )

        for bar, score in zip(bars, scores):
            ax.annotate(
                f"{score:.4f}" if score < 1 else f"{score:.2f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_title(target, fontweight="bold")
        ax.set_ylabel("Validation RMSE")
        ax.set_ylim(0, max(scores) * 1.18)
        ax.tick_params(axis="x", rotation=15)

        sns.despine(ax=ax)

    fig.suptitle(
        "Shared vs. specialized consequence prediction",
        fontsize=13,
        fontweight="bold",
    )

    fig.tight_layout()

    save_figure(fig, "fig1_model_rmse")


def figure_objective_relationships():
    """Plot per-trace objective correlation and disagreements."""

    df = pd.read_csv(OBJECTIVE_CSV)

    required = {
        "capacity",
        "correlation",
        "sign_difference_pct",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {OBJECTIVE_CSV}: {missing}"
        )

    df = df.copy()
    df["capacity"] = df["capacity"].astype(str)

    capacity_order = ["1000", "5000", "10000"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.5, 3.8),
    )

    # Panel A: Per-trace correlation.
    sns.boxplot(
        data=df,
        x="capacity",
        y="correlation",
        order=capacity_order,
        color="#B5D6E8",
        width=0.55,
        showfliers=False,
        ax=axes[0],
    )

    sns.stripplot(
        data=df,
        x="capacity",
        y="correlation",
        order=capacity_order,
        color="#2674A5",
        size=3.5,
        alpha=0.65,
        jitter=0.15,
        ax=axes[0],
    )

    axes[0].set_title(
        "(a) Correlation between consequences",
        fontweight="bold",
    )
    axes[0].set_xlabel("Cache capacity")
    axes[0].set_ylabel("Pearson correlation")

    # Panel B: Decision-sign differences.
    sns.boxplot(
        data=df,
        x="capacity",
        y="sign_difference_pct",
        order=capacity_order,
        color="#F2D39B",
        width=0.55,
        showfliers=False,
        ax=axes[1],
    )

    sns.stripplot(
        data=df,
        x="capacity",
        y="sign_difference_pct",
        order=capacity_order,
        color="#B57213",
        size=3.5,
        alpha=0.65,
        jitter=0.15,
        ax=axes[1],
    )

    axes[1].set_title(
        "(b) Objective sign disagreement",
        fontweight="bold",
    )
    axes[1].set_xlabel("Cache capacity")
    axes[1].set_ylabel("Labeled decisions (%)")

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Relationship between hit and byte-hit consequences",
        fontsize=13,
        fontweight="bold",
    )

    fig.tight_layout()

    save_figure(fig, "fig2_objective_relationships")


def figure_policy_tradeoffs():
    """Plot actual cache performance under different write weights."""

    df = pd.read_csv(POLICY_CSV)

    required = {
        "policy",
        "preference",
        "write_weight",
        "hit_rate_mean",
        "byte_hit_rate_mean",
        "write_ratio_mean",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {POLICY_CSV}: {missing}"
        )

    learned = df.loc[
        df["policy"] == "learned"
    ].copy()

    baselines = df.loc[
        df["policy"] != "learned"
    ].copy()

    if learned.empty:
        raise ValueError("No learned-policy results found")

    if not {
        "always_admit",
        "frequency_3",
    }.issubset(set(baselines["policy"])):
        raise ValueError("Missing reference-policy results")

    baseline_rows = baselines.set_index("policy")

    panels = [
        ("hit_rate_mean", "Object hit rate (%)"),
        ("byte_hit_rate_mean", "Byte-hit rate (%)"),
        ("write_ratio_mean", "Admitted / requested bytes (%)"),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.8, 3.8),
        sharex=True,
    )

    for ax, (metric, ylabel) in zip(axes, panels):

        for preference in PREFERENCE_LABELS:
            subset = learned.loc[
                learned["preference"] == preference
            ].sort_values("write_weight")

            ax.plot(
                subset["write_weight"],
                100 * subset[metric],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=COLORS[preference],
                label=PREFERENCE_LABELS[preference],
            )

        always_value = (
            100 * baseline_rows.loc[
                "always_admit", metric
            ]
        )

        frequency_value = (
            100 * baseline_rows.loc[
                "frequency_3", metric
            ]
        )

        if metric != "write_ratio_mean":
            ax.axhline(
                always_value,
                color="#777777",
                linestyle="--",
                linewidth=1.3,
                label="Always Admit",
            )

            ax.axhline(
                frequency_value,
                color="#333333",
                linestyle=":",
                linewidth=1.5,
                label="FrequencyThreshold(3)",
            )

        ax.set_xlabel("Normalized write weight")
        ax.set_ylabel(ylabel)

        ax.set_xticks(
            sorted(learned["write_weight"].unique())
        )

        sns.despine(ax=ax)

    axes[0].set_title(
        "(a) Object hit rate",
        fontweight="bold",
    )

    axes[1].set_title(
        "(b) Byte-hit rate",
        fontweight="bold",
    )

    axes[2].set_title(
        "(c) Admitted-byte ratio",
        fontweight="bold",
    )

    axes[2].set_ylim(0, 4.0)
    axes[2].text(
        0.02,
        3.6,
        "Baselines: Always Admit = 32.7%, Freq(3) = 20.0%",
        fontsize=8,
    )

    # Use a single legend for the whole figure.
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.075),
        fontsize=9,
    )

    fig.suptitle(
        "Validation cache performance across objective preferences",
        fontsize=13,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0.08, 1, 0.95))

    save_figure(fig, "fig3_policy_tradeoffs")


def main():
    figure_model_comparison()
    figure_objective_relationships()
    figure_policy_tradeoffs()

    print(f"\nAll figures saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
