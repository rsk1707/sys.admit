#!/usr/bin/env python3
"""Compare counterfactual label horizon to observed eviction ages.

Checkpoint 1 professor feedback: the 100-request (synthetic) / 500-request
(real) horizon may be short relative to how long objects stay in cache.
This script measures eviction age under Always Admit + LRU and reports
how it compares to a candidate horizon.

Supports:
  - synthetic Zipf (optionally with churn)
  - real oracleGeneral traces

Run from repository root:
    PYTHONPATH=src python scripts/analyze_eviction_horizon.py --mode synthetic
    PYTHONPATH=src python scripts/analyze_eviction_horizon.py --mode real \\
        --trace /path/to/cluster3.oracleGeneral.sample100.zst --capacity 12673
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cache_research.core import LRUCache, Request
from cache_research.synthetic import generate_zipf_trace


def eviction_ages(trace: list[Request], capacity: int) -> list[int]:
    """Replay AlwaysAdmit+LRU; return ages (in requests) of completed evictions."""
    cache = LRUCache(capacity)
    # key -> request index when admitted
    admitted_at: dict[str, int] = {}
    ages: list[int] = []

    for t, request in enumerate(trace):
        if request.size <= 0 or request.size > cache.capacity:
            continue
        if cache.contains(request.key):
            cache.hit(request.key)
            continue

        # Admit path mirrors LRUCache.admit, but we record eviction ages.
        if request.key in cache.items:
            cache.used_bytes -= cache.items.pop(request.key)
            admitted_at.pop(request.key, None)

        while cache.used_bytes + request.size > cache.capacity:
            key, size = cache.items.popitem(last=False)
            cache.used_bytes -= size
            if key in admitted_at:
                ages.append(t - admitted_at.pop(key))
        cache.items[request.key] = request.size
        cache.used_bytes += request.size
        admitted_at[request.key] = t

    return ages


def summarize(ages: list[int], horizons: list[int]) -> dict:
    if not ages:
        return {"n_evictions": 0}
    arr = np.asarray(ages, dtype=float)
    out = {
        "n_evictions": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
    }
    for h in horizons:
        out[f"frac_evictions_after_horizon_{h}"] = float(np.mean(arr > h))
        out[f"frac_evictions_within_horizon_{h}"] = float(np.mean(arr <= h))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic", "real"], required=True)
    parser.add_argument("--capacity", type=int, default=5000)
    parser.add_argument("--horizons", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--out", type=Path, default=Path("results/horizon_vs_eviction.json"))
    # synthetic
    parser.add_argument("--n-requests", type=int, default=10000)
    parser.add_argument("--n-objects", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--churn-phases", type=int, default=1)
    parser.add_argument("--one-hit-fraction", type=float, default=0.0)
    # real
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--max-records", type=int, default=50_000)
    args = parser.parse_args()

    if args.mode == "synthetic":
        trace = generate_zipf_trace(
            n_requests=args.n_requests,
            n_objects=args.n_objects,
            zipf_alpha=args.alpha,
            seed=args.seed,
            churn_phases=args.churn_phases,
            one_hit_fraction=args.one_hit_fraction,
        )
        meta = {
            "mode": "synthetic",
            "capacity": args.capacity,
            "n_requests": args.n_requests,
            "n_objects": args.n_objects,
            "alpha": args.alpha,
            "seed": args.seed,
            "churn_phases": args.churn_phases,
            "one_hit_fraction": args.one_hit_fraction,
        }
    else:
        if args.trace is None:
            parser.error("--trace is required for --mode real")
        from cache_research.real_trace import iter_requests

        trace = [
            Request(key=str(oid), size=size)
            for oid, size in iter_requests(args.trace, max_records=args.max_records)
        ]
        meta = {
            "mode": "real",
            "capacity": args.capacity,
            "trace": str(args.trace),
            "max_records": args.max_records,
            "n_requests": len(trace),
        }

    ages = eviction_ages(trace, args.capacity)
    stats = summarize(ages, args.horizons)
    result = {**meta, "horizons": args.horizons, "eviction_age": stats}
    print(json.dumps(result, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
