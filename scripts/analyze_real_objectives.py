#!/usr/bin/env python3
"""Analyze counterfactual admission objectives on real Twitter-trace labels.

Mirrors scripts/analyze_objectives.py's label-level analysis (correlation,
sign disagreement, write-cost conflict sweep) but applied to the real-data
CSVs produced by the real-trace pipeline (slurm/real_trace_labels.sbatch,
slurm/cluster10_budget.sbatch) instead of synthetic experiment splits.

Reuses the TRAIN-only normalization scales already fit on synthetic data
(results/objectives/train/scales.json) for the write-cost utility sweep, so
results are directly comparable to the synthetic findings already reported
in the checkpoint (Section 3.2 / Figure 1).

Picks up every CSV under results/real_trace/ automatically -- run again
once cluster10's job finishes (or on its partial output) without any
changes needed.

Run from the repository root:
    PYTHONPATH=src python scripts/analyze_real_objectives.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REAL_ROOT = Path("results/real_trace")
SCALES_PATH = Path("results/objectives/train/scales.json")
SUMMARY_OUT = REAL_ROOT / "real_objective_summary.csv"
CONFLICTS_OUT = REAL_ROOT / "real_write_cost_conflicts.csv"

PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def analyze_file(path: Path, scales: dict):
    df = pd.read_csv(path)
    h = df["net_hit_benefit"].to_numpy(dtype=float)
    b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)

    nonzero = (h != 0) | (b != 0)
    opposite = ((h > 0) & (b < 0)) | ((h < 0) & (b > 0))
    sign_diff = np.sign(h) != np.sign(b)
    both_variable = np.std(h) > 0 and np.std(b) > 0

    summary = dict(
        file=path.name,
        samples=len(df),
        correlation=float(np.corrcoef(h, b)[0, 1]) if both_variable else float("nan"),
        hit_positive_pct=100 * np.mean(h > 0),
        hit_zero_pct=100 * np.mean(h == 0),
        hit_negative_pct=100 * np.mean(h < 0),
        byte_positive_pct=100 * np.mean(b > 0),
        byte_zero_pct=100 * np.mean(b == 0),
        byte_negative_pct=100 * np.mean(b < 0),
        consequential_pct=100 * nonzero.mean(),
        opposite_sign_pct=100 * opposite.mean(),
        sign_difference_pct=100 * sign_diff.mean(),
        sign_difference_consequential_pct=(
            100 * sign_diff[nonzero].mean() if nonzero.any() else float("nan")
        ),
        mean_object_size=float(s.mean()),
        mean_hits=float(h.mean()),
        mean_bytes=float(b.mean()),
    )

    hn = h / scales["hits_rms"]
    bn = b / scales["bytes_rms"]
    sn = s / scales["write_mean_size"]
    utility = {name: wh * hn + wb * bn for name, (wh, wb) in PREFERENCES.items()}

    conflicts = []
    for preference, base in utility.items():
        base_accept = base > 0
        for write_weight in WRITE_WEIGHTS:
            penalized_accept = (base - write_weight * sn) > 0
            conflicts.append(dict(
                file=path.name,
                preference=preference,
                write_weight=write_weight,
                samples=len(df),
                base_accept_pct=100 * base_accept.mean(),
                penalized_accept_pct=100 * penalized_accept.mean(),
                decision_flip_pct=100 * np.mean(base_accept != penalized_accept),
                turned_off_pct=100 * np.mean(base_accept & ~penalized_accept),
                mean_size_of_flips=(
                    float(s[base_accept & ~penalized_accept].mean())
                    if np.any(base_accept & ~penalized_accept) else float("nan")
                ),
            ))

    return summary, conflicts


def main():
    if not SCALES_PATH.exists():
        raise FileNotFoundError(
            f"{SCALES_PATH} not found -- run scripts/analyze_objectives.py "
            f"--split train first (synthetic scales are reused here)"
        )
    with SCALES_PATH.open() as f:
        scales = json.load(f)["scales"]

    required_cols = {"net_hit_benefit", "net_byte_hit_benefit", "object_size"}
    paths = []
    for p in sorted(REAL_ROOT.glob("*.csv")):
        if p.name in {SUMMARY_OUT.name, CONFLICTS_OUT.name}:
            continue
        # Skip CSVs from other scripts sharing this directory (e.g.
        # evaluate_real_policies.py's output) instead of crashing on them --
        # a counterfactual-label CSV always has these three columns.
        header = pd.read_csv(p, nrows=0).columns
        if not required_cols.issubset(header):
            print(f"Skipping {p.name}: not a counterfactual-label CSV (missing {required_cols - set(header)})")
            continue
        paths.append(p)
    if not paths:
        raise FileNotFoundError(f"No label CSVs found in {REAL_ROOT}")

    summaries, all_conflicts = [], []
    for path in paths:
        summary, conflicts = analyze_file(path, scales)
        summaries.append(summary)
        all_conflicts.extend(conflicts)
        print(
            f"{path.name}: {summary['samples']} samples, "
            f"correlation={summary['correlation']:.4f}, "
            f"sign_difference_pct={summary['sign_difference_pct']:.4f}, "
            f"hit_zero_pct={summary['hit_zero_pct']:.2f}, "
            f"byte_zero_pct={summary['byte_zero_pct']:.2f}",
            flush=True,
        )

    REAL_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(SUMMARY_OUT, index=False)
    pd.DataFrame(all_conflicts).to_csv(CONFLICTS_OUT, index=False)
    print(f"\nWrote {SUMMARY_OUT} and {CONFLICTS_OUT}")


if __name__ == "__main__":
    main()
