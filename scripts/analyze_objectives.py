#!/usr/bin/env python3
"""Analyze counterfactual admission objectives without touching the test split.

From the repository root:
    python scripts/analyze_objectives.py --split train
    python scripts/analyze_objectives.py --split val

Inputs: dataset/experiments/{train,val}/*.csv
Outputs: results/objectives/{split}/ (CSV summaries and PNG plots)

All utility normalizers are fitted to TRAIN labels only, including on --split val.
Analyses describe counterfactual labels under FrequencyThreshold(3) continuation;
they are NOT end-to-end policy evaluations or Pareto-frontier results.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("dataset/experiments")
OUT = Path("results/objectives")
REQUIRED = {"net_hit_benefit", "net_byte_hit_benefit", "object_size"}
PATTERN = re.compile(r"^alpha(?P<alpha>[0-9.]+)_cap(?P<capacity>[0-9]+)_(?P<size_dist>uniform|lognormal)_seed(?P<seed>[0-9]+)$")
# Pure hit, pure byte-hit, and balanced preference; write penalties are examined separately.
PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def load_traces(root: Path, split: str):
    paths = sorted((root / split).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files in {root / split}")
    for path in paths:
        match = PATTERN.fullmatch(path.stem)
        if match is None:
            raise ValueError(f"Unexpected trace filename: {path.name}")
        df = pd.read_csv(path)
        missing = REQUIRED - set(df.columns)
        if missing or df.empty:
            raise ValueError(f"Invalid trace {path}: missing={sorted(missing)}, empty={df.empty}")
        if not np.isfinite(df[list(REQUIRED)].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite labels or object sizes in {path}")
        if (df["object_size"] <= 0).any():
            raise ValueError(f"Nonpositive object sizes in {path}")
        info = match.groupdict()
        yield {"trace": path.stem, "alpha": float(info["alpha"]),
               "capacity": int(info["capacity"]), "size_dist": info["size_dist"],
               "seed": int(info["seed"])}, df


def fit_train_scales(root: Path):
    # Pooled training-only RMS consequence magnitudes; mean object size for write cost.
    sum_h2 = sum_b2 = sum_s = n = 0.0
    for _, df in load_traces(root, "train"):
        h = df["net_hit_benefit"].to_numpy(dtype=float)
        b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
        s = df["object_size"].to_numpy(dtype=float)
        sum_h2 += np.square(h).sum()
        sum_b2 += np.square(b).sum()
        sum_s += s.sum()
        n += len(df)
    if n == 0:
        raise ValueError("Empty training split")
    scales = {"hits_rms": float(np.sqrt(sum_h2 / n)),
              "bytes_rms": float(np.sqrt(sum_b2 / n)),
              "write_mean_size": float(sum_s / n)}
    if min(scales.values()) <= 0:
        raise ValueError(f"Invalid training-derived normalization scales: {scales}")
    return scales


def analyze_trace(info, df, scales):
    h = df["net_hit_benefit"].to_numpy(dtype=float)
    b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)
    nonzero = (h != 0) | (b != 0)
    opposite = ((h > 0) & (b < 0)) | ((h < 0) & (b > 0))
    sign_diff = np.sign(h) != np.sign(b)
    both_variable = np.std(h) > 0 and np.std(b) > 0
    summary = dict(info, samples=len(df),
                   correlation=float(np.corrcoef(h, b)[0, 1]) if both_variable else np.nan,
                   hit_positive_pct=100 * np.mean(h > 0),
                   hit_zero_pct=100 * np.mean(h == 0),
                   hit_negative_pct=100 * np.mean(h < 0),
                   byte_positive_pct=100 * np.mean(b > 0),
                   byte_zero_pct=100 * np.mean(b == 0),
                   byte_negative_pct=100 * np.mean(b < 0),
                   consequential_pct=100 * nonzero.mean(),
                   opposite_sign_pct=100 * opposite.mean(),
                   sign_difference_pct=100 * sign_diff.mean(),
                   sign_difference_consequential_pct=(100 * sign_diff[nonzero].mean()
                                                     if nonzero.any() else np.nan),
                   mean_object_size=float(s.mean()),
                   mean_hits=float(h.mean()), mean_bytes=float(b.mean()))

    # Oracle signs here are signs of TRUE counterfactual utility, not model predictions.
    hn, bn, sn = h / scales["hits_rms"], b / scales["bytes_rms"], s / scales["write_mean_size"]
    utility = {name: wh * hn + wb * bn for name, (wh, wb) in PREFERENCES.items()}
    # Compare positive-versus-nonpositive admission decisions; exact ties reject.
    conflicts = []
    for preference, base in utility.items():
        base_accept = base > 0
        for write_weight in WRITE_WEIGHTS:
            penalized_accept = (base - write_weight * sn) > 0
            conflicts.append(dict(info, preference=preference, write_weight=write_weight,
                                  samples=len(df), base_accept_pct=100 * base_accept.mean(),
                                  penalized_accept_pct=100 * penalized_accept.mean(),
                                  decision_flip_pct=100 * np.mean(base_accept != penalized_accept),
                                  turned_off_pct=100 * np.mean(base_accept & ~penalized_accept),
                                  # size is the cost per admission, not cumulative trace writes
                                  mean_size_of_flips=(float(s[base_accept & ~penalized_accept].mean())
                                                      if np.any(base_accept & ~penalized_accept) else np.nan)))
    # Different pure-objective oracle signs (strictly opposing, not zero ties).
    conflict = dict(info, samples=len(df),
                    strict_objective_conflict_pct=100 * opposite.mean(),
                    objective_sign_difference_pct=100 * sign_diff.mean(),
                    objective_sign_difference_consequential_pct=(100 * sign_diff[nonzero].mean()
                                                                 if nonzero.any() else np.nan),
                    opposite_mean_object_size=(float(s[opposite].mean()) if opposite.any() else np.nan),
                    nonopposite_mean_object_size=(float(s[~opposite].mean()) if (~opposite).any() else np.nan))
    return summary, conflict, conflicts


def save_plots(summaries, traces, output, max_scatter, seed):
    # One point per independent trace, preserving heterogeneity rather than pooling labels.
    fig, ax = plt.subplots(figsize=(8, 5))
    for cap, group in summaries.groupby("capacity"):
        ax.scatter(group["alpha"], group["correlation"], label=f"capacity={cap}", alpha=0.72)
    ax.set(xlabel="Zipf alpha", ylabel="Pearson correlation (hit vs byte-hit labels)",
           title="Label correlation across independent traces")
    ax.legend(); fig.tight_layout(); fig.savefig(output / "objective_correlation.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for cap, group in summaries.groupby("capacity"):
        ax.scatter(group["alpha"], group["sign_difference_consequential_pct"],
                   label=f"capacity={cap}", alpha=0.72)
    ax.set(xlabel="Zipf alpha", ylabel="Sign disagreement among consequential labels (%)",
           title="Hit vs byte-hit objective disagreement (includes zero ties)")
    ax.legend(); fig.tight_layout(); fig.savefig(output / "objective_disagreement.png", dpi=170); plt.close(fig)

    # Uniform sample per trace to avoid domination by large traces/capacity groups.
    rng = np.random.default_rng(seed)
    per_trace = max(1, max_scatter // len(traces))
    sampled = []
    for info, df in traces:
        idx = rng.choice(len(df), size=min(per_trace, len(df)), replace=False)
        sampled.append(pd.DataFrame({"hits": df["net_hit_benefit"].to_numpy()[idx],
                                     "bytes": df["net_byte_hit_benefit"].to_numpy()[idx]}))
    points = pd.concat(sampled, ignore_index=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(points["hits"], points["bytes"], s=9, alpha=0.18)
    ax.axhline(0, linewidth=0.7); ax.axvline(0, linewidth=0.7)
    ax.set(xlabel="Counterfactual net hit benefit", ylabel="Counterfactual net byte-hit benefit",
           title=f"Hit vs byte-hit consequences ({len(points):,} sampled decisions)")
    fig.tight_layout(); fig.savefig(output / "objective_scatter.png", dpi=170); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=OUT)
    parser.add_argument("--max-scatter", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_scatter < 1:
        parser.error("--max-scatter must be positive")

    scales = fit_train_scales(args.data_root)  # NEVER fit scales on validation/test
    traces = list(load_traces(args.data_root, args.split))
    output = args.output_root / args.split
    output.mkdir(parents=True, exist_ok=True)
    summaries, conflicts, write_costs = [], [], []
    for info, df in traces:
        a, b, c = analyze_trace(info, df, scales)
        summaries.append(a); conflicts.append(b); write_costs.extend(c)
    summary_df = pd.DataFrame(summaries)
    conflict_df = pd.DataFrame(conflicts)
    write_df = pd.DataFrame(write_costs)
    summary_df.to_csv(output / "objective_summary.csv", index=False)
    conflict_df.to_csv(output / "objective_conflicts.csv", index=False)
    write_df.to_csv(output / "write_cost_conflicts.csv", index=False)
    # Group by independent workload configuration; group averages are trace-level means.
    grouped = (summary_df.groupby(["alpha", "capacity", "size_dist"], as_index=False)
               .agg(traces=("trace", "count"), samples=("samples", "sum"),
                    mean_correlation=("correlation", "mean"),
                    mean_opposite_sign_pct=("opposite_sign_pct", "mean"),
                    mean_sign_difference_pct=("sign_difference_pct", "mean"),
                    mean_sign_difference_consequential_pct=("sign_difference_consequential_pct", "mean")))
    grouped.to_csv(output / "objective_by_workload.csv", index=False)
    with (output / "scales.json").open("w") as f:
        json.dump({"source_split": "train", "scales": scales,
                   "utility": "wh*hits/hits_rms + wb*bytes/bytes_rms - ww*object_size/write_mean_size",
                   "ties": "reject", "preferences": PREFERENCES,
                   "write_weights": WRITE_WEIGHTS,
                   "note": "Label-oracle decisions only; not model predictions or policy replay"}, f, indent=2)
    save_plots(summary_df, traces, output, args.max_scatter, args.seed)
    print(f"Split: {args.split} | traces: {len(traces)} | samples: {summary_df['samples'].sum():,}")
    print("Normalization (fit on TRAIN only):", scales)
    print("Median per-trace correlation:", round(summary_df["correlation"].median(), 4))
    print("Median per-trace sign difference (%):", round(summary_df["sign_difference_pct"].median(), 4))
    print("Median per-trace strict opposite signs (%):", round(summary_df["opposite_sign_pct"].median(), 4))
    print(f"Wrote 4 CSVs, 3 PNGs, and scales.json to {output}")


if __name__ == "__main__":
    main()
