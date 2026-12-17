#!/usr/bin/env python3
"""Weight-space blending (WiSE-FT-style) for the "how much retraining is
needed" RQ3 follow-up (decision_log.md Finding 50).

theta_0 = frozen cluster3-trained MLP (models/mlp_real_multioutput_v1.pt).
theta_1 = theta_0 continued-trained (NOT reinitialized) on the first
FT_FRACTION of cluster10's trace positions. theta_beta = (1-beta)*theta_0
+ beta*theta_1 for beta swept over [0, 1]. Answers whether a partial blend
toward a lightly fine-tuned model recovers most of the benefit of full
retraining, or whether the curve only pays off near beta=1.

theta_0's normalization stats (mean/std/target_mean/target_std) are reused
unchanged for theta_1 and every blended model -- recomputing them from
cluster10 would shift the input/output space theta_0's frozen layers were
trained on, making intermediate betas meaningless.

Live-replay evaluation is stateful and sequential (one LRUCache+Metrics
pair walking the raw trace in order), so cluster10 is split by TRACE
POSITION, not by random row sampling: the first FT_FRACTION of positions
produce theta_1; the eval tail is used for AUC and live replay. Live
replay walks the full trace from position 0 so the cache warms up
naturally over the fine-tune portion, but Metrics only accumulate once
position crosses into the eval tail.

tau (the live admission threshold) is seeded ONCE from theta_0's own
predictions on the fine-tune split's labels (Finding 52 -- using the eval
split's labels instead would be the same oracle-leakage pattern
evaluate_decisions.py already flags for its diagnostic-only oracle_tau
column; recalibrating the SEED per beta, the original Finding 50 design,
was shown to swing the live policy between admitting almost nothing and
admitting literally everything). That seed alone was not enough (Finding
53): it is calibrated against the OFFLINE labels CSV's feature columns,
but live replay computes utility from the live FeatureTracker pipeline --
a different feature-computation pathway for the same positions, which
collapsed accepted_decision_rate to ~0 everywhere regardless of beta. Per
learned.py's own LearnedAdmissionPolicy docstring (Finding 20.4/22.1),
the fix is the adaptive-recalibration mechanism it already implements but
blend_weights_mlp.py wasn't using: target_admit_rate + recalibrate_every/
recalibrate_window track a rolling window of the policy's own live
utility values and recalibrate tau against the live distribution instead
of the static offline one. target_admit_rate is the ft_rows' own true
positive rate (mean(u_true > 0)), matching evaluate_objective_switch.py's
established convention; recalibrate_every=250/recalibrate_window=500 also
match that script's defaults.

FT_FRACTION, FT_LR, and the beta step size are first-pass guesses, not
measured/established conventions -- see Finding 50. The ft_train/ft_val
sub-split is temporal (not random), same reasoning as the outer split --
see Finding 52.

Run from the repository root (requires models/mlp_real_multioutput_v1.pt
pulled locally first -- see Finding 49/50):
    PYTHONPATH=src python scripts/blend_weights_mlp.py
"""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cache_research.core import LRUCache, Metrics, Request, step
from cache_research.learned import (
    LearnedAdmissionPolicy,
    calibrate_utility_threshold,
    fit_real_scales,
    load_mlp_checkpoint,
    predict_consequences,
)
from cache_research.real_trace import iter_requests

SEED = 42
THETA0_CHECKPOINT = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER10_LABELS = Path("results/real_trace/cluster10_horizon500_budget.csv")
TRACE_ROOT = Path(os.environ.get(
    "TWITTER_TRACE_ROOT",
    "/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100",
))
CLUSTER10_TRACE = TRACE_ROOT / "cluster10.oracleGeneral.sample100.zst"
CLUSTER10_CAPACITY = 55068
CLUSTER10_MAX_RECORDS = 500_000  # matches the label window cluster10's CSV was generated over

FT_FRACTION = 0.8      # first 80% of trace positions -> fine-tune theta_1 + compute the tau seed/target_admit_rate
FT_VAL_FRACTION = 0.15  # held-out slice of the fine-tune split, for theta_1's own early stopping
FT_LR = 1e-4            # 10x smaller than theta_0's original 1e-3 -- standard fine-tuning practice
FT_EPOCHS = 1000
FT_PATIENCE = 50
FT_MIN_DELTA = 1e-5

BETAS = [round(0.1 * i, 1) for i in range(11)]  # 0.0, 0.1, ..., 1.0
PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 1.0)

# Adaptive tau recalibration (Finding 53 / learned.py's own Finding 20.4/22.1
# mechanism), matching evaluate_objective_switch.py's established defaults.
RECALIBRATE_EVERY = 250
RECALIBRATE_WINDOW = 500

OUT_PATH = Path("results/real_trace/weight_blend_cluster10.csv")


# Identical to evaluate_decisions.py's implementation (not shared via a
# common module there, so duplicated here rather than importing across
# sibling scripts).
def rankdata_average(a: np.ndarray) -> np.ndarray:
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    new_group = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense = new_group.cumsum()[inv]
    counts = np.bincount(dense)
    cum = np.cumsum(counts)
    avg_rank_per_group = cum - (counts - 1) / 2.0
    return avg_rank_per_group[dense]


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata_average(np.asarray(y_score, dtype=float))
    sum_ranks_pos = ranks[y_true].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auc_pair(y_score: np.ndarray, y_label: np.ndarray) -> tuple[float, float]:
    y_label = np.asarray(y_label, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    auc_all = roc_auc(y_label > 0, y_score)
    nonzero = y_label != 0
    auc_nz = roc_auc(y_label[nonzero] > 0, y_score[nonzero]) if nonzero.any() else float("nan")
    return auc_all, auc_nz


def build_model(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


def blend_state_dicts(state0: dict, state1: dict, beta: float) -> dict:
    return {k: (1 - beta) * state0[k] + beta * state1[k] for k in state0}


def fine_tune(theta0_model, hidden_dim, feature_names, target_names, mean, std, target_mean,
              target_std, ft_train_df, ft_val_df):
    """Continue training theta0_model on the fine-tune split. Returns theta_1's state dict."""
    model = build_model(len(feature_names), hidden_dim, len(target_names))
    model.load_state_dict(deepcopy(theta0_model.state_dict()))

    X_train = (ft_train_df[feature_names].to_numpy(dtype=np.float32) - mean) / std
    y_train = (ft_train_df[target_names].to_numpy(dtype=np.float32) - target_mean) / target_std
    X_val = (ft_val_df[feature_names].to_numpy(dtype=np.float32) - mean) / std
    y_val = (ft_val_df[target_names].to_numpy(dtype=np.float32) - target_mean) / target_std
    X_train_t, y_train_t = torch.from_numpy(X_train), torch.from_numpy(y_train)
    X_val_t, y_val_t = torch.from_numpy(X_val), torch.from_numpy(y_val)

    optimizer = torch.optim.Adam(model.parameters(), lr=FT_LR)
    loss_fn = nn.MSELoss()
    best_val_loss, best_state, wait = float("inf"), None, 0

    for epoch in range(1, FT_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(X_train_t), y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), y_val_t).item()

        if val_loss < best_val_loss - FT_MIN_DELTA:
            best_val_loss, best_state, wait = val_loss, deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if wait >= FT_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Fine-tuning produced no checkpoint")

    # Sanity check: how far did fine-tuning actually move things on
    # cluster10's own held-out slice, relative to theta_0 unchanged?
    model.eval()
    with torch.no_grad():
        theta0_val_loss = loss_fn(theta0_model(X_val_t), y_val_t).item()
    print(f"theta_0 val MSE on ft_val: {theta0_val_loss:.5f} | theta_1 (best) val MSE: {best_val_loss:.5f}")

    return best_state


def live_replay_split(model, checkpoint, scales, hit_weight, byte_weight, write_weight,
                       tau_seed, target_admit_rate, cutoff_position):
    policy = LearnedAdmissionPolicy(
        model, checkpoint, scales, hit_weight, byte_weight, write_weight,
        utility_threshold=tau_seed,
        target_admit_rate=target_admit_rate,
        recalibrate_every=RECALIBRATE_EVERY,
        recalibrate_window=RECALIBRATE_WINDOW,
    )
    cache = LRUCache(CLUSTER10_CAPACITY)
    warmup_metrics, real_metrics = Metrics(), Metrics()
    # policy.decisions/.accepted count across the WHOLE replay (warmup +
    # eval); snapshot their values at the warmup/eval boundary so the
    # admit-rate diagnostic below reflects the eval phase only, not diluted
    # by warmup-phase decisions.
    decisions_at_cutoff, accepted_at_cutoff = None, None
    for position, (obj_id, obj_size) in enumerate(
        iter_requests(CLUSTER10_TRACE, max_records=CLUSTER10_MAX_RECORDS)
    ):
        if decisions_at_cutoff is None and position == cutoff_position + 1:
            decisions_at_cutoff, accepted_at_cutoff = policy.decisions, policy.accepted
        request = Request(key=str(obj_id), size=obj_size)
        m = warmup_metrics if position <= cutoff_position else real_metrics
        step(cache, request, m, policy)
    if decisions_at_cutoff is None:
        decisions_at_cutoff, accepted_at_cutoff = policy.decisions, policy.accepted
    eval_decisions = policy.decisions - decisions_at_cutoff
    eval_accepted = policy.accepted - accepted_at_cutoff
    accepted_decision_rate = eval_accepted / eval_decisions if eval_decisions else float("nan")
    return real_metrics, accepted_decision_rate, policy.utility_threshold


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    theta0_model, checkpoint = load_mlp_checkpoint(THETA0_CHECKPOINT)
    theta0_state = checkpoint["model_state_dict"]
    feature_names = checkpoint["feature_names"]
    target_names = checkpoint["target_names"]
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
    target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)

    labels = pd.read_csv(CLUSTER10_LABELS)
    cutoff_position = int(np.quantile(labels["trace_position"], FT_FRACTION))
    ft_rows = labels[labels["trace_position"] <= cutoff_position].reset_index(drop=True)
    eval_rows = labels[labels["trace_position"] > cutoff_position].reset_index(drop=True)
    if len(ft_rows) == 0 or len(eval_rows) == 0:
        raise ValueError("Fine-tune/eval split produced an empty partition")
    print(f"cluster10 split at trace_position<={cutoff_position}: "
          f"{len(ft_rows):,} fine-tune rows, {len(eval_rows):,} eval rows")

    # Temporal (not random) sub-split, same reasoning as the outer
    # ft_rows/eval_rows split (Finding 50): FeatureTracker-derived features
    # (historical_frequency, eviction_victim_bytes, etc.) are computed from
    # accumulated replay state, so temporally-adjacent rows share structure
    # a random interleave would leak across train/val (Finding 52).
    ft_rows_sorted = ft_rows.sort_values("trace_position").reset_index(drop=True)
    ft_val_cutoff = int(np.quantile(ft_rows_sorted["trace_position"], 1 - FT_VAL_FRACTION))
    ft_train_df = ft_rows_sorted[ft_rows_sorted["trace_position"] <= ft_val_cutoff].reset_index(drop=True)
    ft_val_df = ft_rows_sorted[ft_rows_sorted["trace_position"] > ft_val_cutoff].reset_index(drop=True)

    # Zero-inflation check (decision_log.md's long-standing, never-run-on-
    # real-labels open item): a model can crush MSE just by learning to
    # predict ~0 for the dominant zero-labeled majority, without improving
    # anything that matters for ranking the rare nonzero rows.
    for col in target_names:
        train_zero_pct = 100 * float((ft_train_df[col] == 0).mean())
        val_zero_pct = 100 * float((ft_val_df[col] == 0).mean())
        print(f"{col}: ft_train zero-label {train_zero_pct:.1f}% | ft_val zero-label {val_zero_pct:.1f}%")

    theta1_state = fine_tune(
        theta0_model, checkpoint["hidden_dim"], feature_names, target_names,
        mean, std, target_mean, target_std, ft_train_df, ft_val_df,
    )

    scales = fit_real_scales(CLUSTER10_LABELS)

    # Tau seed + target admit rate (Finding 53): the seed alone (Finding 52,
    # calibrated ONCE from theta_0's own predictions on the fine-tune split's
    # OFFLINE features) collapsed accepted_decision_rate to ~0 everywhere,
    # because live replay's utility values come from a different (live
    # FeatureTracker) feature-computation pathway than the offline labels
    # CSV. target_admit_rate lets LearnedAdmissionPolicy's own adaptive
    # recalibration (learned.py Finding 20.4/22.1 mechanism) track the live
    # distribution instead; the seed just avoids an undefined threshold for
    # the first RECALIBRATE_WINDOW decisions of each replay.
    h_pred_ft_theta0, b_pred_ft_theta0 = predict_consequences(
        checkpoint, theta0_model, ft_rows[feature_names].to_numpy(dtype=np.float32),
    )
    tau_seed, target_admit_rate = {}, {}
    for preference, (hit_w, byte_w) in PREFERENCES.items():
        for write_weight in WRITE_WEIGHTS:
            u_pred_ft = (
                hit_w * h_pred_ft_theta0 / scales["hits_rms"]
                + byte_w * b_pred_ft_theta0 / scales["bytes_rms"]
                - write_weight * ft_rows["object_size"].to_numpy() / scales["write_mean_size"]
            )
            u_true_ft = (
                hit_w * ft_rows["net_hit_benefit"].to_numpy() / scales["hits_rms"]
                + byte_w * ft_rows["net_byte_hit_benefit"].to_numpy() / scales["bytes_rms"]
                - write_weight * ft_rows["object_size"].to_numpy() / scales["write_mean_size"]
            )
            key = (preference, write_weight)
            tau_seed[key] = calibrate_utility_threshold(u_pred_ft, u_true_ft)
            target_admit_rate[key] = float(np.mean(u_true_ft > 0))
            print(f"Tau seed [{preference}, write_weight={write_weight}]: {tau_seed[key]:.4f} "
                  f"| target_admit_rate: {target_admit_rate[key]:.4f}")

    results = []
    beta0_reference = None

    for beta in BETAS:
        blended_state = blend_state_dicts(theta0_state, theta1_state, beta)
        model_beta = build_model(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["output_dim"])
        model_beta.load_state_dict(blended_state)
        model_beta.eval()

        h_pred_eval, b_pred_eval = predict_consequences(
            checkpoint, model_beta, eval_rows[feature_names].to_numpy(dtype=np.float32),
        )

        auc_hits_all, auc_hits_nz = auc_pair(h_pred_eval, eval_rows["net_hit_benefit"].to_numpy())
        auc_bytes_all, auc_bytes_nz = auc_pair(b_pred_eval, eval_rows["net_byte_hit_benefit"].to_numpy())

        for preference, (hit_w, byte_w) in PREFERENCES.items():
            for write_weight in WRITE_WEIGHTS:
                key = (preference, write_weight)

                real_metrics, accepted_decision_rate, final_tau = live_replay_split(
                    model_beta, checkpoint, scales, hit_w, byte_w, write_weight,
                    tau_seed[key], target_admit_rate[key], cutoff_position,
                )

                row = dict(
                    beta=beta, preference=preference, write_weight=write_weight,
                    tau_seed=tau_seed[key], target_admit_rate=target_admit_rate[key],
                    final_tau=final_tau,
                    auc_hits_all=auc_hits_all, auc_hits_nonzero=auc_hits_nz,
                    auc_bytes_all=auc_bytes_all, auc_bytes_nonzero=auc_bytes_nz,
                    hit_rate=real_metrics.hit_rate, byte_hit_rate=real_metrics.byte_hit_rate,
                    admitted_bytes=real_metrics.admitted_bytes, eval_requests=real_metrics.requests,
                    accepted_decision_rate=accepted_decision_rate,
                )
                results.append(row)

                if beta == 0.0 and preference == "balanced" and write_weight == 0.0:
                    beta0_reference = row

    if beta0_reference is not None:
        print(f"\nSanity check -- beta=0 (balanced, write_weight=0.0): "
              f"hit_rate={beta0_reference['hit_rate']:.4f}, "
              f"byte_hit_rate={beta0_reference['byte_hit_rate']:.4f}, "
              f"accepted_decision_rate={beta0_reference['accepted_decision_rate']:.4f}. "
              "Compare by hand against a plain theta_0-only replay over the "
              "same eval window to confirm the blending machinery is wired correctly.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
