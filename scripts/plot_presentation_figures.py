"""Generate the remaining presentation figures (dataset figure already made
by plot_cluster_sizes.py). All numbers are copied from docs/decision_log.md
Findings 8, 12, 16, 19, 42/45/46 -- see those for provenance, not re-derived
here.

Run from the repository root:

    python scripts/plot_presentation_figures.py

Outputs (results/figures/ and reports/figures/):
    fig_rq2_correlation.png / .pdf
    fig_rq3_pooled_nuance.png / .pdf
    fig_rq3_feature_correlation.png / .pdf
    fig_overhead_latency.png / .pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

OUTPUT_DIRS = [Path("results/figures"), Path("reports/figures")]

COLORS = {
    "cluster3": "#2674A5",
    "cluster10": "#E69F00",
    "cluster45": "#009E73",
    "always_admit": "#929292",
    "single": "#E69F00",
    "pooled": "#2674A5",
    "hit": "#2674A5",
    "byte": "#E69F00",
    "model": "#2674A5",
    "features": "#E69F00",
}

sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)


def save_figure(fig, name):
    for output_dir in OUTPUT_DIRS:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.{{png,pdf}}")


def fig_rq2_correlation():
    """Finding 14: hit/byte-benefit correlation per cluster (full-window,
    corrected; cluster10 was 1.0000 on the earlier partial-window run)."""
    clusters = ["cluster3", "cluster45", "cluster10"]
    values = [0.459, 0.5442, 0.8620]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(clusters, values, color=[COLORS[c] for c in clusters], width=0.55)

    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=11, fontweight="bold")

    ax.set_ylabel("Hit/byte-benefit correlation")
    ax.set_ylim(0, 1.15)
    ax.set_title("Trade-off strength depends on the workload", fontweight="bold")
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, "fig_rq2_correlation")


def fig_rq3_pooled_nuance():
    """Finding 46: cluster45 always_admit vs single vs pooled (live policy),
    plus hit- vs byte-benefit AUC for the same pooled cluster."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Panel A: live policy gap-closing (bytes preference, cluster45, MMoE --
    # same architecture as panel B's AUC breakdown, exact numbers from
    # Table 1 in docs/model_architecture_comparison.md / Finding 45)
    labels = ["always_admit", "single-cluster\n(unseen)", "pooled\n(in training)"]
    values = [0.4535, 0.3818, 0.4512]
    colors = [COLORS["always_admit"], COLORS["single"], COLORS["pooled"]]
    bars = axes[0].bar(labels, values, color=colors, width=0.55)
    for bar, v in zip(bars, values):
        axes[0].annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Byte-hit rate (cluster45)")
    axes[0].set_ylim(0, 0.6)
    axes[0].set_title("(a) Pooling closes most of the gap (MMoE)", fontweight="bold")
    sns.despine(ax=axes[0])

    # Panel B: prediction-level AUC, hit vs byte (pooled MMoE, cluster45)
    targets = ["hit-benefit", "byte-benefit"]
    auc = [0.693, 0.476]
    bars2 = axes[1].bar(targets, auc, color=[COLORS["hit"], COLORS["byte"]], width=0.5)
    axes[1].axhline(0.5, color="#777777", linestyle="--", linewidth=1.2)
    axes[1].text(1.35, 0.52, "random", fontsize=9, color="#777777")
    for bar, v in zip(bars2, auc):
        axes[1].annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("AUC (pooled, cluster45)")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("(b) Hit-benefit learned; byte-benefit isn't", fontweight="bold")
    sns.despine(ax=axes[1])

    fig.tight_layout()
    save_figure(fig, "fig_rq3_pooled_nuance")


def fig_rq3_feature_correlation():
    """Finding 16: corr(object_size, net_byte_hit_benefit) per cluster."""
    clusters = ["cluster3\n(train)", "cluster45\n(held out)", "cluster10\n(held out)"]
    values = [0.0399, 0.3447, 0.3585]
    colors = [COLORS["cluster3"], COLORS["cluster45"], COLORS["cluster10"]]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(clusters, values, color=colors, width=0.55)
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("corr(object_size, byte-benefit)")
    ax.set_ylim(0, 0.45)
    ax.set_title("The size-to-byte-benefit link is real -- just weaker on cluster3", fontweight="bold")
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, "fig_rq3_feature_correlation")


def fig_overhead_latency():
    """Finding 19: extract_features() latency vs. history length, with the
    model's own flat inference cost drawn underneath for scale."""
    history = np.array([1_000, 10_000, 50_000, 100_000, 200_000, 500_000])
    latency_ms = np.array([0.620, 6.310, 35.350, 69.210, 140.043, 358.219])
    model_us = 100.84  # flat, independent of history length

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(history, latency_ms, marker="o", color=COLORS["features"], linewidth=2, label="extract_features() cost")
    ax.axhline(model_us / 1000, color=COLORS["model"], linestyle="--", linewidth=1.8, label="Model inference (flat, ~0.1ms)")

    ax.annotate("358ms\n(500K history)", xy=(500_000, 358.219), xytext=(120_000, 260),
                arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=10, fontweight="bold")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cache / history length (requests)")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("The model is cheap; feature extraction is the bottleneck", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, "fig_overhead_latency")


def fig_rq1_switch_demo():
    """Finding 24 (retrained model, uncalibrated, 2nd-half-of-replay numbers).
    NOTE: this is hits_only vs. bytes_only as two frozen-weight settings of
    the same model, not the literal mid-trace switch row -- that exact row
    was only confirmed pre-retrain (Finding 15). Flagged to the user, not
    silently substituted."""
    settings = ["hits_only\nweighting", "bytes_only\nweighting"]
    hit_rate = [0.7345, 0.6636]
    byte_rate = [0.5587, 0.5973]

    x = np.arange(len(settings))
    width = 0.32

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    b1 = ax.bar(x - width / 2, hit_rate, width, label="hit_rate", color=COLORS["hit"])
    b2 = ax.bar(x + width / 2, byte_rate, width, label="byte_hit_rate", color=COLORS["byte"])

    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(settings)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Rate (cluster3, 2nd half of replay)")
    ax.set_title("Each weighting wins on its own objective", fontweight="bold")
    ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=10)
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, "fig_rq1_switch_demo")


def main():
    fig_rq2_correlation()
    fig_rq3_pooled_nuance()
    fig_rq3_feature_correlation()
    fig_overhead_latency()
    fig_rq1_switch_demo()


if __name__ == "__main__":
    main()
