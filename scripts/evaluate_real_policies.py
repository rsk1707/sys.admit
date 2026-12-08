#!/usr/bin/env python3
"""End-to-end admission policy evaluation on real Twitter-trace data.

Checkpoint 2 professor feedback:
  - Compare learned policy against Always Admit and *tuned* frequency /
    size thresholds (not only FrequencyThreshold(3)).
  - Optional byte proxy: predicted_ΔB := predicted_ΔH * object_size.
  - Uses O(1) FeatureTracker so WINDOW can be raised safely.

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_real_policies.py
    PYTHONPATH=src python scripts/evaluate_real_policies.py --byte-proxy
    PYTHONPATH=src python scripts/evaluate_real_policies.py --window 50000
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.core import (
    FrequencyThreshold,
    LRUCache,
    Metrics,
    Request,
    always_admit,
    size_threshold,
    step,
)
from cache_research.learned import (
    LearnedAdmissionPolicy,
    fit_real_scales,
    load_mlp_checkpoint,
)
from cache_research.real_trace import iter_requests

TRACE_ROOT = Path(os.environ.get(
    "TWITTER_TRACE_ROOT",
    "/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100",
))
CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
OUT_DIR = Path("results/real_trace")

CLUSTERS = [
    {"name": "cluster3", "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst", "capacity": 12673},
    {"name": "cluster10", "path": TRACE_ROOT / "cluster10.oracleGeneral.sample100.zst", "capacity": 55068},
    {"name": "cluster45", "path": TRACE_ROOT / "cluster45.oracleGeneral.sample100.zst", "capacity": 96548},
]

PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 1.0)
FREQUENCY_KS = (1, 2, 3, 4, 5)
SIZE_PERCENTILES = (25, 50, 75)


def replay(trace, capacity, policy):
    cache = LRUCache(capacity)
    metrics = Metrics()
    t0 = time.time()
    for request in trace:
        step(cache, request, metrics, policy)
    elapsed = time.time() - t0
    decisions = getattr(policy, "decisions", None)
    accepted = getattr(policy, "accepted", None)
    return {
        "requests": metrics.requests,
        "hit_rate": metrics.hit_rate,
        "byte_hit_rate": metrics.byte_hit_rate,
        "admitted_bytes": metrics.admitted_bytes,
        "admitted_bytes_per_requested_byte": (
            metrics.admitted_bytes / metrics.requested_bytes if metrics.requested_bytes else 0.0
        ),
        "accepted_decision_rate": (accepted / decisions if decisions else None),
        "elapsed_seconds": elapsed,
    }


def size_baselines_for_trace(trace):
    sizes = np.array([r.size for r in trace], dtype=float)
    baselines = []
    seen = set()
    for p in SIZE_PERCENTILES:
        t = int(np.percentile(sizes, p))
        if t in seen:
            continue
        seen.add(t)
        baselines.append((f"size_p{p}_{t}", size_threshold(t)))
    return baselines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=15_000)
    parser.add_argument("--byte-proxy", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--labels", type=Path, default=CLUSTER3_LABELS)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "real_policy_evaluation.csv")
    args = parser.parse_args()

    model, checkpoint = load_mlp_checkpoint(args.checkpoint)
    scales = fit_real_scales(args.labels)
    print(f"Real-data utility scales (fit on cluster3): {scales}")
    print(f"byte_proxy={args.byte_proxy} window={args.window}")

    records = []
    for cfg in CLUSTERS:
        print(f"\n=== {cfg['name']} (window={args.window}) ===", flush=True)
        trace = [
            Request(key=str(oid), size=size)
            for oid, size in iter_requests(cfg["path"], max_records=args.window)
        ]
        common = {"cluster": cfg["name"], "capacity": cfg["capacity"], "byte_proxy": args.byte_proxy}

        baselines = [("always_admit", always_admit)]
        baselines += [(f"frequency_{k}", FrequencyThreshold(k)) for k in FREQUENCY_KS]
        baselines += size_baselines_for_trace(trace)

        for name, policy in baselines:
            outcome = replay(trace, cfg["capacity"], policy)
            print(
                f"  {name}: hit_rate={outcome['hit_rate']:.4f} "
                f"byte_hit_rate={outcome['byte_hit_rate']:.4f} "
                f"write_ratio={outcome['admitted_bytes_per_requested_byte']:.4f} "
                f"({outcome['elapsed_seconds']:.1f}s)",
                flush=True,
            )
            records.append({**common, "policy": name, "preference": "", "write_weight": None, **outcome})

        for preference, write_weight in itertools.product(PREFERENCES, WRITE_WEIGHTS):
            hit_weight, byte_weight = PREFERENCES[preference]
            policy = LearnedAdmissionPolicy(
                model, checkpoint, scales, hit_weight, byte_weight, write_weight,
                byte_proxy=args.byte_proxy,
            )
            outcome = replay(trace, cfg["capacity"], policy)
            print(
                f"  learned[{preference}, ww={write_weight}]: hit_rate={outcome['hit_rate']:.4f} "
                f"byte_hit_rate={outcome['byte_hit_rate']:.4f} "
                f"write_ratio={outcome['admitted_bytes_per_requested_byte']:.4f} "
                f"({outcome['elapsed_seconds']:.1f}s)",
                flush=True,
            )
            records.append({
                **common, "policy": "learned", "preference": preference,
                "write_weight": write_weight, **outcome,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
