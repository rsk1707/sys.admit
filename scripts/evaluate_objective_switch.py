#!/usr/bin/env python3
"""Mid-trace objective-switching experiment with threshold calibration.

Checkpoint 2 professor feedback on the prior switch demo:
  - hits-only was admitting nothing (write ratio 0); that is a collapsed
    policy, not a true objective contrast.
  - Calibrate the utility threshold on cluster3 labels so predicted admit
    rate matches label admit rate for hits-only / bytes-only.
  - Each fixed setting should do best on its own objective in the 2nd half.

Checkpoint 2 P0 follow-up (decision_log.md Finding 20.4/22.1): one-time
calibration did not fix the collapse -- hits-only's 2nd-half accept rate
still falls to ~0.04%. True labels do not drift across the replay window
(checked directly from the label CSV), so this is a live, self-selected
feature-distribution-shift artifact, not the data changing. --adaptive
recalibrates the threshold periodically against the replay's own recent
utility distribution instead of fixing it once offline.

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_objective_switch.py
    PYTHONPATH=src python scripts/evaluate_objective_switch.py --no-calibrate
    PYTHONPATH=src python scripts/evaluate_objective_switch.py --adaptive \\
        --out results/real_trace/real_objective_switch_adaptive.csv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.core import LRUCache, Metrics, Request, step
from cache_research.learned import (
    LearnedAdmissionPolicy,
    calibrate_utility_threshold,
    fit_real_scales,
    load_mlp_checkpoint,
    predict_consequences,
)
from cache_research.real_trace import iter_requests

TRACE_ROOT = Path(os.environ.get(
    "TWITTER_TRACE_ROOT",
    "/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100",
))
CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
OUT_PATH = Path("results/real_trace/real_objective_switch.csv")

CLUSTER = {
    "name": "cluster3",
    "path": TRACE_ROOT / "cluster3.oracleGeneral.sample100.zst",
    "capacity": 12673,
}
HITS_ONLY = (1.0, 0.0, 0.0)
BYTES_ONLY = (0.0, 1.0, 0.0)


def fit_preference_threshold(labels_csv: Path, checkpoint, model, scales, weights) -> tuple[float, float]:
    """Calibrate tau on cluster3 labels for a fixed preference (ww from weights).

    Returns (tau, target_admit_rate) -- the latter is the offline aggregate's
    own true admit rate (mean(u_true > 0)), a property of the training
    cluster's label distribution, not a per-decision oracle value. Reused as
    the adaptive recalibration target (--adaptive) since it requires no
    future information beyond what calibrate_utility_threshold already uses.
    """
    df = pd.read_csv(labels_csv)
    feature_names = checkpoint["feature_names"]
    X = df[feature_names].to_numpy(dtype=np.float32)
    h_pred, b_pred = predict_consequences(checkpoint, model, X)
    h_true = df["net_hit_benefit"].to_numpy(dtype=float)
    b_true = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)
    hit_w, byte_w, write_w = weights
    u_true = (
        hit_w * h_true / scales["hits_rms"]
        + byte_w * b_true / scales["bytes_rms"]
        - write_w * s / scales["write_mean_size"]
    )
    u_pred = (
        hit_w * h_pred / scales["hits_rms"]
        + byte_w * b_pred / scales["bytes_rms"]
        - write_w * s / scales["write_mean_size"]
    )
    tau = calibrate_utility_threshold(u_pred, u_true)
    target_admit_rate = float(np.mean(u_true > 0))
    print(
        f"  calibrate {weights}: target_admit={100 * target_admit_rate:.1f}% "
        f"pred@0={100 * np.mean(u_pred > 0):.1f}% tau={tau:.6f} "
        f"pred@tau={100 * np.mean(u_pred > tau):.1f}% "
        f"pred_dH mean/median={np.mean(h_pred):.4f}/{np.median(h_pred):.4f}",
        flush=True,
    )
    return tau, target_admit_rate


def replay_two_halves(trace, capacity, policy, switch_at, switch_to=None):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=15_000)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--byte-proxy", action="store_true")
    parser.add_argument(
        "--adaptive", action="store_true",
        help=(
            "Periodically recalibrate the utility threshold against the "
            "live replay's own recent utility distribution, instead of "
            "fixing it once from the offline aggregate (Finding 20.4/22.1: "
            "the once-only threshold does not track the replay's "
            "self-selected feature distribution -- the collapse happens "
            "even though true labels do not drift within the replay)."
        ),
    )
    parser.add_argument("--recalibrate-every", type=int, default=250)
    parser.add_argument("--recalibrate-window", type=int, default=500)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--labels", type=Path, default=CLUSTER3_LABELS)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    model, checkpoint = load_mlp_checkpoint(args.checkpoint)
    scales = fit_real_scales(args.labels)
    print(
        f"scales={scales} calibrate={not args.no_calibrate} "
        f"byte_proxy={args.byte_proxy} adaptive={args.adaptive}"
    )

    target_hits = target_bytes = None
    if args.no_calibrate:
        tau_hits = tau_bytes = 0.0
    else:
        print("Fitting utility thresholds on cluster3 labels:")
        tau_hits, target_hits = fit_preference_threshold(
            args.labels, checkpoint, model, scales, HITS_ONLY
        )
        tau_bytes, target_bytes = fit_preference_threshold(
            args.labels, checkpoint, model, scales, BYTES_ONLY
        )

    switch_at = args.window // 2
    trace = [
        Request(key=str(oid), size=size)
        for oid, size in iter_requests(CLUSTER["path"], max_records=args.window)
    ]
    print(f"Loaded {len(trace)} requests from {CLUSTER['name']}, switch at {switch_at}")

    runs = {
        "hits_only": (HITS_ONLY, None, tau_hits, target_hits),
        "bytes_only": (BYTES_ONLY, None, tau_bytes, target_bytes),
        # Switch keeps the hits threshold until flip; after flip uses bytes weights.
        # Threshold stays at hits calibration for first half; for second half we
        # retune by swapping the policy threshold at the switch point below.
        "switch_hits_to_bytes": (HITS_ONLY, BYTES_ONLY, tau_hits, target_hits),
    }

    records = []
    for run_name, (start_weights, switch_to, tau, target) in runs.items():
        policy = LearnedAdmissionPolicy(
            model, checkpoint, scales, *start_weights,
            utility_threshold=tau,
            byte_proxy=args.byte_proxy,
            target_admit_rate=target if args.adaptive else None,
            recalibrate_every=args.recalibrate_every if args.adaptive else 0,
            recalibrate_window=args.recalibrate_window,
        )
        # For the switch run, change threshold when weights flip.
        if run_name == "switch_hits_to_bytes" and switch_to is not None:
            cache = LRUCache(CLUSTER["capacity"])
            metrics = [Metrics(), Metrics()]
            decisions_at_switch = accepted_at_switch = 0
            for i, request in enumerate(trace):
                if i == switch_at:
                    decisions_at_switch = policy.decisions
                    accepted_at_switch = policy.accepted
                    policy.set_weights(*switch_to)
                    policy.utility_threshold = tau_bytes
                    policy.target_admit_rate = target_bytes if args.adaptive else None
                half = metrics[0] if i < switch_at else metrics[1]
                step(cache, request, half, policy)
            decisions_total, accepted_total = policy.decisions, policy.accepted
            decisions_second = decisions_total - decisions_at_switch
            first_half = {
                "requests": metrics[0].requests,
                "hit_rate": metrics[0].hit_rate,
                "byte_hit_rate": metrics[0].byte_hit_rate,
                "admitted_bytes_per_requested_byte": (
                    metrics[0].admitted_bytes / metrics[0].requested_bytes
                    if metrics[0].requested_bytes else 0.0
                ),
                "accepted_decision_rate": (
                    accepted_at_switch / decisions_at_switch if decisions_at_switch else None
                ),
            }
            second_half = {
                "requests": metrics[1].requests,
                "hit_rate": metrics[1].hit_rate,
                "byte_hit_rate": metrics[1].byte_hit_rate,
                "admitted_bytes_per_requested_byte": (
                    metrics[1].admitted_bytes / metrics[1].requested_bytes
                    if metrics[1].requested_bytes else 0.0
                ),
                "accepted_decision_rate": (
                    (accepted_total - accepted_at_switch) / decisions_second
                    if decisions_second else None
                ),
            }
        else:
            first_half, second_half = replay_two_halves(
                trace, CLUSTER["capacity"], policy, switch_at, switch_to
            )

        for half_name, outcome in (("first_half", first_half), ("second_half", second_half)):
            records.append({
                "cluster": CLUSTER["name"],
                "run": run_name,
                "half": half_name,
                "utility_threshold_hits": tau_hits,
                "utility_threshold_bytes": tau_bytes,
                "byte_proxy": args.byte_proxy,
                "adaptive": args.adaptive,
                "final_utility_threshold": policy.utility_threshold,
                **outcome,
            })
        print(
            f"{run_name}: "
            f"first hit={first_half['hit_rate']:.4f} byte={first_half['byte_hit_rate']:.4f} "
            f"write={first_half['admitted_bytes_per_requested_byte']:.4f} | "
            f"second hit={second_half['hit_rate']:.4f} byte={second_half['byte_hit_rate']:.4f} "
            f"write={second_half['admitted_bytes_per_requested_byte']:.4f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
