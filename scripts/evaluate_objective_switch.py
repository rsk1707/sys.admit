#!/usr/bin/env python3
"""Mid-trace objective-switching experiment on real Twitter-trace data.

Addresses checkpoint feedback item 1: "See how predictions hold up when
new preferences change future admission decisions and cache contents."
Every existing evaluation (evaluate_real_policies.py) sweeps objective
preference ACROSS separate full-trace replays, each starting from an empty
cache -- never within a single replay. This is the first experiment that
tests the actual RQ1 claim directly: does flipping the decision layer's
weights partway through a SINGLE replay -- same frozen model, same cache
state already built up under the old objective, no retraining -- actually
redirect behavior toward the new objective?

Three replays over the identical WINDOW-request trace, each from a fresh
empty cache:
  - hits_only:   weights fixed at (1, 0, 0) the whole way (baseline)
  - bytes_only:  weights fixed at (0, 1, 0) the whole way (baseline)
  - switch:      starts at (1, 0, 0), flips to (0, 1, 0) at SWITCH_AT on
                 the SAME policy object, keeps going -- no reload

Metrics are reported separately for the first and second half of each run
(split at the same SWITCH_AT point in all three, even for the two fixed
baselines, so the halves are directly comparable). The claim under test:
switch's second-half numbers should land close to bytes_only's second half
(not hits_only's), while switch's first half matches hits_only's first
half.

SCOPE NOTE (see docs/decision_log.md Finding 10): LearnedAdmission calls
extract_features(), which scans the ENTIRE accumulated history on every
miss -- not bounded. Same WINDOW=15,000 used in evaluate_real_policies.py
for this reason, not a new risk.

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_objective_switch.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cache_research.core import LRUCache, Metrics, Request, extract_features, step
from cache_research.real_trace import iter_requests

TRACE_ROOT = Path("/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100")
CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
OUT_PATH = Path("results/real_trace/real_objective_switch.csv")

# cluster3: the model's own training cluster -- isolates "does switching
# work at all" from "does it still work on an unseen cluster" (Finding 9's
# transfer-failure question), which is a separate thing to test later.
CLUSTER = {"name": "cluster3", "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst", "capacity": 12673}
WINDOW = 15_000
SWITCH_AT = WINDOW // 2

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]
HITS_ONLY = (1.0, 0.0, 0.0)
BYTES_ONLY = (0.0, 1.0, 0.0)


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


class LearnedAdmission:
    """Frozen MLP admission policy with configurable, re-settable objective
    weights -- same model/forward pass as evaluate_real_policies.py, plus
    set_weights() so the SAME instance can change objective mid-replay."""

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

    def set_weights(self, hit_weight, byte_weight, write_weight):
        self.hit_weight = hit_weight
        self.byte_weight = byte_weight
        self.write_weight = write_weight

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


def replay_two_halves(trace, capacity, policy, switch_at, switch_to=None):
    """Replay the full trace through one policy instance, tracking metrics
    separately for [0, switch_at) and [switch_at, len(trace)). If switch_to
    is given, the policy's weights change to it exactly at switch_at on
    this same instance -- same cache, same running feature history."""
    cache = LRUCache(capacity)
    metrics = [Metrics(), Metrics()]
    decisions_at_switch = accepted_at_switch = 0

    for i, request in enumerate(trace):
        if i == switch_at:
            decisions_at_switch = policy.decisions
            accepted_at_switch = policy.accepted
            if switch_to is not None:
                policy.set_weights(*switch_to)
        half = metrics[0] if i < switch_at else metrics[1]
        step(cache, request, half, policy)

    decisions_total, accepted_total = policy.decisions, policy.accepted
    decisions_second = decisions_total - decisions_at_switch
    accept_rate = [
        accepted_at_switch / decisions_at_switch if decisions_at_switch else None,
        (accepted_total - accepted_at_switch) / decisions_second if decisions_second else None,
    ]

    def summarize(m, rate):
        return {
            "requests": m.requests,
            "hit_rate": m.hit_rate,
            "byte_hit_rate": m.byte_hit_rate,
            "admitted_bytes_per_requested_byte": (
                m.admitted_bytes / m.requested_bytes if m.requested_bytes else 0.0
            ),
            "accepted_decision_rate": rate,
        }

    return summarize(metrics[0], accept_rate[0]), summarize(metrics[1], accept_rate[1])


def main():
    model, checkpoint = load_model(CHECKPOINT_PATH)
    scales = fit_real_scales(CLUSTER3_LABELS)
    print(f"Real-data utility scales (fit on cluster3): {scales}")

    trace = [
        Request(key=str(oid), size=size)
        for oid, size in iter_requests(CLUSTER["path"], max_records=WINDOW)
    ]
    print(f"Loaded {len(trace)} requests from {CLUSTER['name']}, switch at request {SWITCH_AT}")

    runs = {
        "hits_only": (HITS_ONLY, None),
        "bytes_only": (BYTES_ONLY, None),
        "switch_hits_to_bytes": (HITS_ONLY, BYTES_ONLY),
    }

    records = []
    for run_name, (start_weights, switch_to) in runs.items():
        policy = LearnedAdmission(model, checkpoint, scales, *start_weights)
        first_half, second_half = replay_two_halves(trace, CLUSTER["capacity"], policy, SWITCH_AT, switch_to)
        for half_name, outcome in (("first_half", first_half), ("second_half", second_half)):
            records.append({"cluster": CLUSTER["name"], "run": run_name, "half": half_name, **outcome})
        print(
            f"{run_name}: "
            f"first_half hit_rate={first_half['hit_rate']:.4f} byte_hit_rate={first_half['byte_hit_rate']:.4f} "
            f"write_ratio={first_half['admitted_bytes_per_requested_byte']:.4f} | "
            f"second_half hit_rate={second_half['hit_rate']:.4f} byte_hit_rate={second_half['byte_hit_rate']:.4f} "
            f"write_ratio={second_half['admitted_bytes_per_requested_byte']:.4f}",
            flush=True,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
