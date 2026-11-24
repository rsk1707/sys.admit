#!/usr/bin/env python3
"""Measure deployment-relevant inference cost for the real-data predictor.

Addresses the "inference costs and realistic deployment feasibility"
discussion: the model itself (770 params) is expected to be cheap, but
that has never actually been measured -- only its training time (92-104s,
train_real.py). The suspected real bottleneck, extract_features()'s
unbounded history scan (docs/decision_log.md Finding 10), has also never
been measured directly, only reasoned about. This script measures both,
plus end-to-end per-decision latency in an actual replay, so the
deployment discussion is grounded in numbers rather than assumption.

Four measurements, written to results/real_trace/inference_cost.json:

1. Model-only inference latency (batch size 1, matching how
   LearnedAdmission actually calls it during replay -- one object at a
   time, not batched). Expected to be microseconds -- comparable to
   RL-Cache's reported 16us/4us per request at batch=4096 (see
   docs/inference_cost_survey.md once written), though RL-Cache batches
   and we don't here.
2. Model memory footprint: parameter bytes + normalization-tensor bytes +
   on-disk checkpoint size.
3. extract_features() cost as a function of accumulated history length
   (1K through 500K requests) -- turns "there's a known O(n) scaling
   issue" into an actual measured curve.
4. End-to-end per-decision latency in a real replay (window=15,000,
   same scope limit used elsewhere for this exact cost reason) -- the
   number that actually reflects deployment conditions, not an isolated
   microbenchmark.

Run from the repository root:
    PYTHONPATH=src python scripts/measure_inference_cost.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cache_research.core import (
    FrequencyThreshold,
    LRUCache,
    Metrics,
    Request,
    extract_features,
    step,
)
from cache_research.real_trace import iter_requests

TRACE_ROOT = Path("/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100")
CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
OUT_PATH = Path("results/real_trace/inference_cost.json")

CLUSTER = {"name": "cluster3", "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst", "capacity": 12673}

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]
HITS_ONLY = (1.0, 0.0, 0.0)  # arbitrary for latency purposes -- objective doesn't affect cost

HISTORY_LENGTHS_AND_REPEATS = [
    (1_000, 500),
    (10_000, 200),
    (50_000, 100),
    (100_000, 50),
    (200_000, 30),
    (500_000, 15),
]
MODEL_LATENCY_REPEATS = 5_000
REPLAY_WINDOW = 15_000  # same scope-limited window used in evaluate_real_policies.py


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["target_names"] != TARGETS:
        raise ValueError("Expected shared model with hit and byte-hit outputs")
    model = nn.Sequential(
        nn.Linear(checkpoint["input_dim"], checkpoint["hidden_dim"]),
        nn.ReLU(),
        nn.Linear(checkpoint["hidden_dim"], checkpoint["output_dim"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def fit_real_scales(labels_csv: Path) -> dict:
    df = pd.read_csv(labels_csv)
    h = df["net_hit_benefit"].to_numpy(dtype=float)
    b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)
    return {
        "hits_rms": float(np.sqrt(np.mean(h ** 2))),
        "bytes_rms": float(np.sqrt(np.mean(b ** 2))),
        "write_mean_size": float(s.mean()),
    }


def measure_model_latency(feature_count, model, repeats):
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(feature_count,)).astype(np.float32))
    for _ in range(50):  # warmup
        with torch.no_grad():
            model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x)
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1e6  # microseconds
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
    policy = FrequencyThreshold(3)
    cache = LRUCache(capacity)
    metrics = Metrics()
    position = 0
    results = []
    for length, repeats in HISTORY_LENGTHS_AND_REPEATS:
        if length >= len(trace):
            print(f"  skipping history_length={length}: trace too short ({len(trace)} requests)")
            continue
        while position < length:
            step(cache, trace[position], metrics, policy)
            position += 1
        history_slice = trace[:length]
        incoming = trace[length]
        t0 = time.perf_counter()
        for _ in range(repeats):
            extract_features(cache, incoming, history_slice)
        elapsed = time.perf_counter() - t0
        per_call_ms = elapsed / repeats * 1000
        print(f"  history_length={length:>7,}: {per_call_ms:.3f} ms/call ({repeats} calls)")
        results.append({"history_length": length, "ms_per_call": per_call_ms, "repeats": repeats})
    return results


class LearnedAdmission:
    """Same frozen-MLP admission policy as evaluate_real_policies.py, with
    per-decision timing added so inference+feature-extraction cost can be
    isolated from the rest of the O(1) cache-admission path."""

    def __init__(self, model, checkpoint, scales, hit_weight, byte_weight, write_weight):
        self.model = model
        self.features = checkpoint["feature_names"]
        self.mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["std"], dtype=np.float32)
        self.target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
        self.target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)
        self.scales = scales
        self.hit_weight = hit_weight
        self.byte_weight = byte_weight
        self.write_weight = write_weight
        self.history = []
        self.decisions = 0
        self.accepted = 0
        self.call_seconds = []

    def observe(self, request):
        self.history.append(request)

    def __call__(self, cache, request):
        t0 = time.perf_counter()
        self.decisions += 1
        features = extract_features(cache, request, self.history[:-1]).as_dict()
        x = np.array([features[name] for name in self.features], dtype=np.float32)
        x = torch.from_numpy((x - self.mean) / self.std)
        with torch.no_grad():
            normalized = self.model(x).numpy()
        predicted = normalized * self.target_std + self.target_mean
        hit_benefit, byte_benefit = predicted
        utility = (
            self.hit_weight * float(hit_benefit) / self.scales["hits_rms"]
            + self.byte_weight * float(byte_benefit) / self.scales["bytes_rms"]
            - self.write_weight * request.size / self.scales["write_mean_size"]
        )
        decision = bool(utility > 0 and request.size <= cache.capacity)
        self.accepted += decision
        self.call_seconds.append(time.perf_counter() - t0)
        return decision


def measure_replay_latency(trace, capacity, model, checkpoint, scales):
    policy = LearnedAdmission(model, checkpoint, scales, *HITS_ONLY)
    cache = LRUCache(capacity)
    metrics = Metrics()
    for request in trace:
        step(cache, request, metrics, policy)
    call_us = np.array(policy.call_seconds) * 1e6
    return {
        "decisions": policy.decisions,
        "mean_us": float(call_us.mean()) if len(call_us) else None,
        "median_us": float(np.median(call_us)) if len(call_us) else None,
        "p99_us": float(np.percentile(call_us, 99)) if len(call_us) else None,
        "max_us": float(call_us.max()) if len(call_us) else None,
    }


def main():
    model, checkpoint = load_model(CHECKPOINT_PATH)
    feature_names = checkpoint["feature_names"]
    scales = fit_real_scales(CLUSTER3_LABELS)

    print("=== Model-only inference latency (batch size 1) ===")
    model_latency = measure_model_latency(len(feature_names), model, MODEL_LATENCY_REPEATS)
    print(model_latency)

    print("\n=== Model memory footprint ===")
    model_memory = measure_model_memory(model, checkpoint, CHECKPOINT_PATH)
    print(model_memory)

    max_history = max(length for length, _ in HISTORY_LENGTHS_AND_REPEATS)
    print(f"\nLoading {CLUSTER['name']} trace (up to {max_history + 1:,} requests)...")
    trace = [
        Request(key=str(oid), size=size)
        for oid, size in iter_requests(CLUSTER["path"], max_records=max_history + 1)
    ]

    print("\n=== extract_features() cost vs. history length ===")
    scaling = measure_extract_features_scaling(trace, CLUSTER["capacity"])

    print(f"\n=== End-to-end per-decision latency (replay, window={REPLAY_WINDOW}) ===")
    replay_latency = measure_replay_latency(trace[:REPLAY_WINDOW], CLUSTER["capacity"], model, checkpoint, scales)
    print(replay_latency)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "model_latency_us": model_latency,
            "model_memory": model_memory,
            "extract_features_scaling_ms": scaling,
            "replay_decision_latency_us": replay_latency,
        }, f, indent=2)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
