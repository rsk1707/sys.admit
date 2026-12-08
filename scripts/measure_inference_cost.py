#!/usr/bin/env python3
"""Measure deployment-relevant inference cost (Torch vs NumPy, scan vs tracker).

Checkpoint 2 professor feedback:
  - 100 µs for a 770-param MLP is mostly framework overhead; report a plain
    NumPy forward pass.
  - Feature extraction should be O(1) via per-object hash maps (FeatureTracker).

Run from the repository root:
    PYTHONPATH=src python scripts/measure_inference_cost.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from cache_research.core import (
    FrequencyThreshold,
    FeatureTracker,
    LRUCache,
    Metrics,
    Request,
    extract_features,
    step,
)
from cache_research.learned import (
    LearnedAdmissionPolicy,
    NumpyMLP,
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
OUT_PATH = Path("results/real_trace/inference_cost.json")

CLUSTER = {"name": "cluster3", "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst", "capacity": 12673}
HITS_ONLY = (1.0, 0.0, 0.0)

HISTORY_LENGTHS_AND_REPEATS = [
    (1_000, 500),
    (10_000, 200),
    (50_000, 100),
    (100_000, 50),
    (200_000, 30),
    (500_000, 15),
]
MODEL_LATENCY_REPEATS = 5_000
REPLAY_WINDOW = 15_000


def measure_torch_latency(feature_count, model, repeats):
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(feature_count,)).astype(np.float32))
    for _ in range(50):
        with torch.no_grad():
            model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x)
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1e6
    return {
        "mean_us": float(times.mean()),
        "median_us": float(np.median(times)),
        "p99_us": float(np.percentile(times, 99)),
        "repeats": repeats,
    }


def measure_numpy_latency(feature_count, checkpoint, repeats):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(feature_count,)).astype(np.float32)
    mlp = NumpyMLP(checkpoint)
    for _ in range(50):
        mlp(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        mlp(x)
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1e6
    return {
        "mean_us": float(times.mean()),
        "median_us": float(np.median(times)),
        "p99_us": float(np.percentile(times, 99)),
        "repeats": repeats,
    }


def measure_model_memory(model, checkpoint, checkpoint_path: Path):
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    aux_bytes = sum(
        torch.as_tensor(checkpoint[k]).numel() * torch.as_tensor(checkpoint[k]).element_size()
        for k in ("mean", "std", "target_mean", "target_std")
    )
    return {
        "param_count": sum(p.numel() for p in model.parameters()),
        "param_bytes": param_bytes,
        "normalization_bytes": aux_bytes,
        "total_memory_bytes": param_bytes + aux_bytes,
        "checkpoint_file_bytes": checkpoint_path.stat().st_size if checkpoint_path.exists() else None,
    }


def measure_extract_features_scaling(trace, capacity):
    """Legacy full-history scan cost curve (for before/after comparison)."""
    policy = FrequencyThreshold(3)
    cache = LRUCache(capacity)
    metrics = Metrics()
    position = 0
    results = []
    for length, repeats in HISTORY_LENGTHS_AND_REPEATS:
        if length >= len(trace):
            print(f"  skipping history_length={length}: trace too short")
            continue
        while position < length:
            step(cache, trace[position], metrics, policy)
            position += 1
        history_slice = trace[:length]
        incoming = trace[length]
        t0 = time.perf_counter()
        for _ in range(repeats):
            extract_features(cache, incoming, history_slice)
        per_call_ms = (time.perf_counter() - t0) / repeats * 1000
        print(f"  scan  history_length={length:>7,}: {per_call_ms:.3f} ms/call")
        results.append({"history_length": length, "ms_per_call": per_call_ms, "repeats": repeats, "mode": "scan"})
    return results


def measure_tracker_features_scaling(trace, capacity):
    """O(1) FeatureTracker cost curve."""
    policy = FrequencyThreshold(3)
    cache = LRUCache(capacity)
    metrics = Metrics()
    tracker = FeatureTracker()
    position = 0
    results = []
    for length, repeats in HISTORY_LENGTHS_AND_REPEATS:
        if length >= len(trace):
            continue
        while position < length:
            step(cache, trace[position], metrics, policy)
            tracker.observe(trace[position])
            position += 1
        incoming = trace[length]
        t0 = time.perf_counter()
        for _ in range(repeats):
            tracker.features(cache, incoming)
        per_call_ms = (time.perf_counter() - t0) / repeats * 1000
        print(f"  track history_length={length:>7,}: {per_call_ms:.3f} ms/call")
        results.append({"history_length": length, "ms_per_call": per_call_ms, "repeats": repeats, "mode": "tracker"})
    return results


def measure_replay_latency(trace, capacity, model, checkpoint, scales, use_numpy):
    policy = LearnedAdmissionPolicy(
        model, checkpoint, scales, *HITS_ONLY, use_numpy=use_numpy
    )
    cache = LRUCache(capacity)
    metrics = Metrics()
    call_seconds = []
    for request in trace:
        t0 = time.perf_counter()
        # Manually time observe+decision path similar to step misses.
        # Use step for correctness; time only policy calls via wrapper.
        before = policy.decisions
        step(cache, request, metrics, policy)
        if policy.decisions > before:
            call_seconds.append(time.perf_counter() - t0)
    call_us = np.array(call_seconds) * 1e6
    return {
        "decisions": policy.decisions,
        "mean_us": float(call_us.mean()) if len(call_us) else None,
        "median_us": float(np.median(call_us)) if len(call_us) else None,
        "p99_us": float(np.percentile(call_us, 99)) if len(call_us) else None,
        "max_us": float(call_us.max()) if len(call_us) else None,
        "use_numpy": use_numpy,
    }


def main():
    model, checkpoint = load_mlp_checkpoint(CHECKPOINT_PATH)
    feature_names = checkpoint["feature_names"]
    scales = fit_real_scales(CLUSTER3_LABELS)

    print("=== Torch model-only latency (batch size 1) ===")
    torch_latency = measure_torch_latency(len(feature_names), model, MODEL_LATENCY_REPEATS)
    print(torch_latency)

    print("\n=== NumPy model-only latency (batch size 1) ===")
    numpy_latency = measure_numpy_latency(len(feature_names), checkpoint, MODEL_LATENCY_REPEATS)
    print(numpy_latency)

    print("\n=== Model memory footprint ===")
    model_memory = measure_model_memory(model, checkpoint, CHECKPOINT_PATH)
    print(model_memory)

    max_history = max(length for length, _ in HISTORY_LENGTHS_AND_REPEATS)
    print(f"\nLoading {CLUSTER['name']} trace (up to {max_history + 1:,} requests)...")
    trace = [
        Request(key=str(oid), size=size)
        for oid, size in iter_requests(CLUSTER["path"], max_records=max_history + 1)
    ]

    print("\n=== extract_features scan cost vs history length ===")
    scan_scaling = measure_extract_features_scaling(trace, CLUSTER["capacity"])

    print("\n=== FeatureTracker cost vs history length ===")
    tracker_scaling = measure_tracker_features_scaling(trace, CLUSTER["capacity"])

    print(f"\n=== End-to-end replay latency (window={REPLAY_WINDOW}, tracker+torch) ===")
    replay_torch = measure_replay_latency(
        trace[:REPLAY_WINDOW], CLUSTER["capacity"], model, checkpoint, scales, use_numpy=False
    )
    print(replay_torch)

    print(f"\n=== End-to-end replay latency (window={REPLAY_WINDOW}, tracker+numpy) ===")
    replay_numpy = measure_replay_latency(
        trace[:REPLAY_WINDOW], CLUSTER["capacity"], model, checkpoint, scales, use_numpy=True
    )
    print(replay_numpy)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "torch_model_latency_us": torch_latency,
            "numpy_model_latency_us": numpy_latency,
            "model_memory": model_memory,
            "extract_features_scaling_ms": scan_scaling + tracker_scaling,
            "replay_decision_latency_us_torch": replay_torch,
            "replay_decision_latency_us_numpy": replay_numpy,
        }, f, indent=2)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
