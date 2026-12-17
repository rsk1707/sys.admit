#!/usr/bin/env python3
"""End-to-end admission policy evaluation on real Twitter-trace data.

Checkpoint 2 professor feedback:
  - Compare learned policy against Always Admit and *tuned* frequency /
    size thresholds (not only FrequencyThreshold(3)).
  - Optional byte proxy: predicted_ΔB := predicted_ΔH * object_size.
  - Uses O(1) FeatureTracker so WINDOW can be raised safely.

Group 2 diagnostic (decision_log.md Finding 26, Diagnostic 2): this script
has always used utility_threshold=0.0 for every cluster -- never tried a
calibrated threshold. --calibrate computes, per cluster, an oracle
threshold from THAT cluster's own label CSV (calibrate_utility_threshold,
same mechanism as evaluate_decisions.py's oracle_tau column and
evaluate_objective_switch.py's --adaptive). This isolates how much of the
cross-cluster hit-rate gap is "we never tried the right threshold" vs. a
genuine ranking failure -- it is a diagnostic upper bound (a deployment
without retraining would not have a held-out cluster's own true labels),
not a proposed deployment procedure.

Model-experimentation branch (decision_log.md Finding 33, extended for
MMoE): --model-type {mlp,gbdt,mmoe} swaps the predictor; baselines,
replay, calibration, and output schema are all unchanged so the three
architectures are directly comparable.

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_real_policies.py
    PYTHONPATH=src python scripts/evaluate_real_policies.py --byte-proxy
    PYTHONPATH=src python scripts/evaluate_real_policies.py --window 50000
    PYTHONPATH=src python scripts/evaluate_real_policies.py --calibrate \\
        --out results/real_trace/real_policy_evaluation_calibrated.csv
    PYTHONPATH=src python scripts/evaluate_real_policies.py --model-type gbdt \\
        --checkpoint models/gbdt_real_multioutput_v1.joblib \\
        --out results/real_trace/real_policy_evaluation_gbdt.csv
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
from cache_research.features import with_derived_features
from cache_research.gbdt_model import (
    GBDTAdmissionPolicy,
    load_gbdt_checkpoint,
    predict_consequences_gbdt,
)
from cache_research.learned import (
    LearnedAdmissionPolicy,
    calibrate_utility_threshold,
    fit_real_scales,
    load_mlp_checkpoint,
    predict_consequences,
)
from cache_research.mmoe_model import load_mmoe_checkpoint
from cache_research.real_trace import iter_requests

TRACE_ROOT = Path(os.environ.get(
    "TWITTER_TRACE_ROOT",
    "/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100",
))
CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
OUT_DIR = Path("results/real_trace")

CLUSTERS = [
    {
        "name": "cluster3",
        "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst",
        "capacity": 12673,
        "labels": CLUSTER3_LABELS,
    },
    {
        "name": "cluster10",
        "path": TRACE_ROOT / "cluster10.oracleGeneral.sample100.zst",
        "capacity": 55068,
        "labels": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    },
    {
        "name": "cluster45",
        "path": TRACE_ROOT / "cluster45.oracleGeneral.sample100.zst",
        "capacity": 96548,
        "labels": Path("results/real_trace/cluster45_horizon500.csv"),
    },
    {
        "name": "cluster49",
        "path": TRACE_ROOT / "cluster49.oracleGeneral.sample100.zst",
        "capacity": 541789,
        "labels": Path("results/real_trace/cluster49_horizon500.csv"),
    },
    {
        "name": "cluster50",
        "path": TRACE_ROOT / "cluster50.oracleGeneral.sample100.zst",
        "capacity": 3550914,
        "labels": Path("results/real_trace/cluster50_horizon500.csv"),
    },
    {
        "name": "cluster53",
        "path": TRACE_ROOT / "cluster53.oracleGeneral.sample100.zst",
        "capacity": 921373,
        "labels": Path("results/real_trace/cluster53_horizon500.csv"),
    },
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


def oracle_taus_for_cluster(labels_csv, checkpoint, predict_fn, scales, byte_proxy):
    """Diagnostic-only per-cluster thresholds (Finding 26, Diagnostic 2):
    calibrate utility_threshold against THIS cluster's own true labels, one
    tau per (preference, write_weight). Isolates "wrong threshold" from
    "wrong ranking" -- not a deployable procedure (a real deployment would
    not have a held-out cluster's own true labels available)."""
    df = with_derived_features(pd.read_csv(labels_csv))
    feature_names = checkpoint["feature_names"]
    X = df[feature_names].to_numpy(dtype=np.float32)
    h_pred, b_pred_model = predict_fn(X)
    s = df["object_size"].to_numpy(dtype=float)
    b_pred = h_pred * s if byte_proxy else b_pred_model
    h_true = df["net_hit_benefit"].to_numpy(dtype=float)
    b_true = df["net_byte_hit_benefit"].to_numpy(dtype=float)

    taus = {}
    for preference, write_weight in itertools.product(PREFERENCES, WRITE_WEIGHTS):
        hit_w, byte_w = PREFERENCES[preference]
        u_true = (
            hit_w * h_true / scales["hits_rms"]
            + byte_w * b_true / scales["bytes_rms"]
            - write_weight * s / scales["write_mean_size"]
        )
        u_pred = (
            hit_w * h_pred / scales["hits_rms"]
            + byte_w * b_pred / scales["bytes_rms"]
            - write_weight * s / scales["write_mean_size"]
        )
        taus[(preference, write_weight)] = calibrate_utility_threshold(u_pred, u_true)
    return taus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=["mlp", "gbdt", "mmoe"], default="mlp")
    parser.add_argument("--window", type=int, default=15_000)
    parser.add_argument("--byte-proxy", action="store_true")
    parser.add_argument(
        "--calibrate", action="store_true",
        help=(
            "Diagnostic only (Finding 26): use a per-cluster oracle-"
            "calibrated utility_threshold instead of the 0.0 this script "
            "has always used. Isolates threshold-choice failures from "
            "ranking failures; not a deployable no-retrain procedure."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=CLUSTER3_LABELS)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "real_policy_evaluation.csv")
    args = parser.parse_args()

    if args.model_type == "gbdt":
        checkpoint_path = args.checkpoint or Path("models/gbdt_real_multioutput_v1.joblib")
        checkpoint = load_gbdt_checkpoint(checkpoint_path)
        predict_fn = lambda X: predict_consequences_gbdt(checkpoint, X)

        def make_policy(hit_weight, byte_weight, write_weight, utility_threshold):
            return GBDTAdmissionPolicy(
                checkpoint, scales, hit_weight, byte_weight, write_weight,
                byte_proxy=args.byte_proxy, utility_threshold=utility_threshold,
            )
    elif args.model_type == "mmoe":
        checkpoint_path = args.checkpoint or Path("models/mmoe_real_multioutput_v1.pt")
        model, checkpoint = load_mmoe_checkpoint(checkpoint_path)
        predict_fn = lambda X: predict_consequences(checkpoint, model, X)

        def make_policy(hit_weight, byte_weight, write_weight, utility_threshold):
            return LearnedAdmissionPolicy(
                model, checkpoint, scales, hit_weight, byte_weight, write_weight,
                byte_proxy=args.byte_proxy, utility_threshold=utility_threshold,
            )
    else:
        checkpoint_path = args.checkpoint or CHECKPOINT_PATH
        model, checkpoint = load_mlp_checkpoint(checkpoint_path)
        predict_fn = lambda X: predict_consequences(checkpoint, model, X)

        def make_policy(hit_weight, byte_weight, write_weight, utility_threshold):
            return LearnedAdmissionPolicy(
                model, checkpoint, scales, hit_weight, byte_weight, write_weight,
                byte_proxy=args.byte_proxy, utility_threshold=utility_threshold,
            )

    scales = fit_real_scales(args.labels)
    print(f"model_type={args.model_type} checkpoint={checkpoint_path}")
    print(f"Real-data utility scales (fit on cluster3): {scales}")
    print(f"byte_proxy={args.byte_proxy} window={args.window} calibrate={args.calibrate}")

    records = []
    for cfg in CLUSTERS:
        print(f"\n=== {cfg['name']} (window={args.window}) ===", flush=True)
        trace = [
            Request(key=str(oid), size=size)
            for oid, size in iter_requests(cfg["path"], max_records=args.window)
        ]
        common = {
            "cluster": cfg["name"], "capacity": cfg["capacity"],
            "byte_proxy": args.byte_proxy, "model_type": args.model_type,
        }

        taus = {}
        if args.calibrate:
            taus = oracle_taus_for_cluster(cfg["labels"], checkpoint, predict_fn, scales, args.byte_proxy)
            print(f"  oracle taus: { {k: round(v, 4) for k, v in taus.items()} }", flush=True)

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
            tau = taus.get((preference, write_weight), 0.0)
            policy = make_policy(hit_weight, byte_weight, write_weight, tau)
            outcome = replay(trace, cfg["capacity"], policy)
            print(
                f"  learned[{preference}, ww={write_weight}, tau={tau:.4f}]: "
                f"hit_rate={outcome['hit_rate']:.4f} "
                f"byte_hit_rate={outcome['byte_hit_rate']:.4f} "
                f"write_ratio={outcome['admitted_bytes_per_requested_byte']:.4f} "
                f"({outcome['elapsed_seconds']:.1f}s)",
                flush=True,
            )
            records.append({
                **common, "policy": "learned", "preference": preference,
                "write_weight": write_weight, "calibrated": args.calibrate,
                "utility_threshold": tau, **outcome,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
