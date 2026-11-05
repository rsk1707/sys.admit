#!/usr/bin/env python3
"""End-to-end admission policy evaluation on real Twitter-trace data.

Mirrors the synthetic Experiment 3 (scripts/evaluate_policies.py): a frozen
learned admission policy is swept across objective preferences and
write-cost weights, compared against Always Admit and FrequencyThreshold(3)
baselines, with LRU eviction fixed throughout.

SCOPE NOTE (see docs/decision_log.md Finding 10): LearnedAdmission calls
extract_features(), which scans the ENTIRE accumulated history on every
miss -- not bounded. This has the same O(n^2)-shaped cost as the
counterfactual-generation deepcopy issue already fixed, just unfixed here.
To stay tractable without repeating that multi-hour mistake, this script
deliberately replays only a small prefix of each cluster (WINDOW below),
not the full trace. Flagged as a known limitation, not silently hidden.

Uses the real-data model (models/mlp_real_multioutput_v1.pt, trained on
cluster3, 9 features -- cache_capacity excluded, see Finding 9) and
real-data-derived utility scales (fit on cluster3's own labels, not the
synthetic scales, since this model was trained on real units).

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_real_policies.py
"""
import itertools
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
    always_admit,
    extract_features,
    step,
)
from cache_research.real_trace import iter_requests
from cache_research.core import Request

TRACE_ROOT = Path("/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100")
CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
OUT_DIR = Path("results/real_trace")

WINDOW = 15_000  # deliberately small -- see SCOPE NOTE above

CLUSTERS = [
    {"name": "cluster3", "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst", "capacity": 12673},
    {"name": "cluster10", "path": TRACE_ROOT / "cluster10.oracleGeneral.sample100.zst", "capacity": 55068},
    # Intermediate cluster on both churn and object-size diversity -- see
    # docs/decision_log.md. Capacity matches the one used for its own
    # counterfactual-label generation run, same convention as cluster3/10.
    {"name": "cluster45", "path": TRACE_ROOT / "cluster45.oracleGeneral.sample100.zst", "capacity": 96548},
]

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]
PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 1.0)  # scoped down from synthetic's 5-point sweep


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
    """Utility-weight scales fit on cluster3's own labels (the training
    cluster), mirroring how scales.json was fit on TRAIN-only synthetic
    data -- but in real units, since this model was trained on real labels."""
    df = pd.read_csv(labels_csv)
    h = df["net_hit_benefit"].to_numpy(dtype=float)
    b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)
    return {
        "hits_rms": float(np.sqrt(np.mean(h ** 2))),
        "bytes_rms": float(np.sqrt(np.mean(b ** 2))),
        "write_mean_size": float(s.mean()),
    }


class LearnedAdmission:
    """Frozen MLP admission policy with configurable objective weights."""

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

    def observe(self, request):
        self.history.append(request)

    def __call__(self, cache, request):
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
        return decision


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


def main():
    model, checkpoint = load_model(CHECKPOINT_PATH)
    scales = fit_real_scales(CLUSTER3_LABELS)
    print(f"Real-data utility scales (fit on cluster3): {scales}")

    records = []
    for cfg in CLUSTERS:
        print(f"\n=== {cfg['name']} (window={WINDOW}) ===", flush=True)
        trace = [
            Request(key=str(oid), size=size)
            for oid, size in iter_requests(cfg["path"], max_records=WINDOW)
        ]
        common = {"cluster": cfg["name"], "capacity": cfg["capacity"]}

        for name, policy in (("always_admit", always_admit), ("frequency_3", FrequencyThreshold(3))):
            outcome = replay(trace, cfg["capacity"], policy)
            print(f"  {name}: hit_rate={outcome['hit_rate']:.4f} byte_hit_rate={outcome['byte_hit_rate']:.4f} "
                  f"write_ratio={outcome['admitted_bytes_per_requested_byte']:.4f} "
                  f"({outcome['elapsed_seconds']:.1f}s)", flush=True)
            records.append({**common, "policy": name, "preference": "", "write_weight": None, **outcome})

        for preference, write_weight in itertools.product(PREFERENCES, WRITE_WEIGHTS):
            hit_weight, byte_weight = PREFERENCES[preference]
            policy = LearnedAdmission(model, checkpoint, scales, hit_weight, byte_weight, write_weight)
            outcome = replay(trace, cfg["capacity"], policy)
            print(f"  learned[{preference}, ww={write_weight}]: hit_rate={outcome['hit_rate']:.4f} "
                  f"byte_hit_rate={outcome['byte_hit_rate']:.4f} "
                  f"write_ratio={outcome['admitted_bytes_per_requested_byte']:.4f} "
                  f"({outcome['elapsed_seconds']:.1f}s)", flush=True)
            records.append({
                **common, "policy": "learned", "preference": preference,
                "write_weight": write_weight, **outcome,
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "real_policy_evaluation.csv"
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
