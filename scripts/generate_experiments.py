#!/usr/bin/env python3
"""Generate reproducible counterfactual datasets, one workload per Slurm task.

Run from the repository root with PYTHONPATH=src.
All seeds identify independent synthetic request traces. The same workload families
appear in all three splits, so this tests unseen traces, NOT unseen workload families.
"""
import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from cache_research.dataset import generate_dataset
from cache_research.synthetic import generate_zipf_trace

ALPHAS = (0.8, 1.2, 1.6)
CAPACITIES = (1000, 5000, 10000)
SIZE_DISTS = ("uniform", "lognormal")
SPLIT_SEEDS = {
    "train": (42, 43, 44),
    "val": (100, 101),
    "test": (200, 201, 202),
}


def tasks():
    # Stable mapping; 18 workload families per seed, ordered by split.
    return [
        {"split": split, "seed": seed, "alpha": alpha,
         "capacity": capacity, "size_dist": size_dist}
        for split, seeds in SPLIT_SEEDS.items()
        for seed in seeds
        for alpha, capacity, size_dist in itertools.product(ALPHAS, CAPACITIES, SIZE_DISTS)
    ]


def summary_stats(df):
    h = df["net_hit_benefit"]
    b = df["net_byte_hit_benefit"]
    # Sign disagreement excludes cases where both effects are zero; report
    # opposite signs separately from one-zero/one-nonzero cases.
    opposite_sign = ((h > 0) & (b < 0)) | ((h < 0) & (b > 0))
    sign_difference = (h.gt(0).astype(int) - h.lt(0).astype(int)) != (
        b.gt(0).astype(int) - b.lt(0).astype(int)
    )
    consequential = (h != 0) | (b != 0)
    return {
        "examples": len(df),
        "hit_positive_pct": float(100 * (h > 0).mean()),
        "hit_zero_pct": float(100 * (h == 0).mean()),
        "hit_negative_pct": float(100 * (h < 0).mean()),
        "byte_positive_pct": float(100 * (b > 0).mean()),
        "byte_zero_pct": float(100 * (b == 0).mean()),
        "byte_negative_pct": float(100 * (b < 0).mean()),
        "hit_mean": float(h.mean()),
        "byte_mean": float(b.mean()),
        "hit_byte_correlation": (
            float(h.corr(b)) if h.nunique() > 1 and b.nunique() > 1 else None
        ),
        "opposite_sign_pct": float(100 * opposite_sign.mean()),
        "sign_difference_pct": float(100 * sign_difference.mean()),
        "sign_difference_when_consequential_pct": (
            float(100 * sign_difference[consequential].mean())
            if consequential.any() else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--n-requests", type=int, default=10000)
    parser.add_argument("--n-objects", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--output-root", type=Path, default=Path("dataset/experiments"))
    parser.add_argument(
        "--churn-phases",
        type=int,
        default=1,
        help=">1 re-ranks Zipf popularity each phase (Checkpoint 1 churn feedback)",
    )
    parser.add_argument(
        "--one-hit-fraction",
        type=float,
        default=0.0,
        help="Fraction of requests that are unique one-shot objects",
    )
    args = parser.parse_args()

    configs = tasks()
    if args.list_tasks:
        for i, cfg in enumerate(configs):
            print(f"{i:3d}  {cfg}")
        print(f"Total tasks: {len(configs)}")
        return
    if args.task_id is None or not 0 <= args.task_id < len(configs):
        parser.error(f"--task-id must be between 0 and {len(configs)-1}")
    if args.horizon <= 0 or args.n_requests <= args.horizon:
        parser.error("Require 0 < horizon < n-requests")
    if args.n_objects <= 0:
        parser.error("--n-objects must be positive")
    if args.churn_phases < 1:
        parser.error("--churn-phases must be >= 1")
    if not 0.0 <= args.one_hit_fraction < 1.0:
        parser.error("--one-hit-fraction must be in [0, 1)")

    cfg = configs[args.task_id]
    outdir = args.output_root / cfg["split"]
    outdir.mkdir(parents=True, exist_ok=True)
    stem = (f"alpha{cfg['alpha']}_cap{cfg['capacity']}_"
            f"{cfg['size_dist']}_seed{cfg['seed']}")
    if args.churn_phases > 1 or args.one_hit_fraction > 0.0:
        stem += f"_churn{args.churn_phases}_oh{args.one_hit_fraction:g}"
    csv_path = outdir / f"{stem}.csv"
    metadata_path = outdir / f"{stem}.json"

    print(f"Task {args.task_id}/{len(configs)-1}: {cfg}", flush=True)
    trace = generate_zipf_trace(
        n_requests=args.n_requests,
        n_objects=args.n_objects,
        zipf_alpha=cfg["alpha"],
        seed=cfg["seed"],
        size_dist=cfg["size_dist"],
        churn_phases=args.churn_phases,
        one_hit_fraction=args.one_hit_fraction,
    )
    n_rows = generate_dataset(
        trace=trace,
        cache_capacity=cfg["capacity"],
        horizon=args.horizon,
        output_path=str(csv_path),
    )
    if n_rows == 0:
        raise RuntimeError(f"No counterfactual samples generated: {cfg}")
    df = pd.read_csv(csv_path)
    required = {"net_hit_benefit", "net_byte_hit_benefit", "trace_position"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"Missing expected columns: {required - set(df.columns)}")
    if df["trace_position"].max() + args.horizon >= args.n_requests:
        raise RuntimeError("Found a counterfactual without a complete future horizon")

    record = {
        "task_id": args.task_id,
        **cfg,
        "n_requests": args.n_requests,
        "n_objects": args.n_objects,
        "horizon": args.horizon,
        "churn_phases": args.churn_phases,
        "one_hit_fraction": args.one_hit_fraction,
        "continuation": "FrequencyThreshold(3)",
        "main_replay_policy": "FrequencyThreshold(3)",
        "csv": str(csv_path),
        **summary_stats(df),
    }
    # Each task writes unique files: no concurrent writes to a shared summary.
    metadata_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
