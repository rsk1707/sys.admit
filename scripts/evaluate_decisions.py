#!/usr/bin/env python3
"""Decision-level evaluation of the real-data consequence predictor.

Addresses checkpoint feedback item 6: since the admission decision depends
only on the SIGN of the utility score U, grade the model there directly --
match rate (does the model's admit/reject call agree with the label's own
admit/reject call) and AUC (does ranking objects by predicted utility
separate "admitting truly helps" from "it doesn't") -- rather than relying
only on net_hit_benefit/net_byte_hit_benefit RMSE (train_real.py), which
measures magnitude error, not decision-outcome error.

True utility/decision come directly from each row's own counterfactual
labels (no model involved). Predicted utility/decision come from running
the trained model on the same rows' feature columns. Reuses the same
(cluster x preference x write_weight) grid already swept in
evaluate_real_policies.py, including its convention of fitting utility
scales ONCE on cluster3 (the training cluster) and reusing them unchanged
on cluster10/cluster45 -- a frozen decision layer, not recalibrated per
cluster, matching the deployment scenario RQ3 is actually testing.

Pure label-level computation (no trace replay), so this is cheap -- no
extract_features() cost caveat applies here.

Also reports a nonzero-only variant of match_rate and AUC alongside the
all-rows numbers, addressing feedback item 3's zero-label concern applied
directly to this metric: at write_weight=0, a large fraction of rows have
u_true exactly 0 (no counterfactual difference between admit and reject),
and a continuous model output essentially never lands exactly on 0 --
so every zero-true-utility row is mechanically a "mismatch" for
match_rate, and gets folded into AUC's negative class, regardless of
whether the model is any good. The nonzero-only columns strip those rows
out to show the model's actual decision-level skill on the rows where the
label carries real information.

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_decisions.py
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
LABEL_CSVS = {
    "cluster3": CLUSTER3_LABELS,
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
OUT_PATH = Path("results/real_trace/real_decision_evaluation.csv")

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]
PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 1.0)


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
    cluster) -- same convention as evaluate_real_policies.py."""
    df = pd.read_csv(labels_csv)
    h = df["net_hit_benefit"].to_numpy(dtype=float)
    b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)
    return {
        "hits_rms": float(np.sqrt(np.mean(h ** 2))),
        "bytes_rms": float(np.sqrt(np.mean(b ** 2))),
        "write_mean_size": float(s.mean()),
    }


def rankdata_average(a: np.ndarray) -> np.ndarray:
    """Average-rank (1-indexed), ties split evenly -- same convention as
    scipy.stats.rankdata(method="average"), reimplemented here since scipy
    isn't already a project dependency."""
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
    """AUC via its equivalence to the Mann-Whitney U statistic: the
    probability a random true-positive outranks a random true-negative."""
    y_true = np.asarray(y_true, dtype=bool)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata_average(np.asarray(y_score, dtype=float))
    sum_ranks_pos = ranks[y_true].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    model, checkpoint = load_model(CHECKPOINT_PATH)
    feature_names = checkpoint["feature_names"]
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
    target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)

    scales = fit_real_scales(CLUSTER3_LABELS)
    print(f"Real-data utility scales (fit on cluster3, frozen for all clusters): {scales}")

    records = []
    for cluster_name, csv_path in LABEL_CSVS.items():
        df = pd.read_csv(csv_path)

        X = df[feature_names].to_numpy(dtype=np.float32)
        X_norm = torch.from_numpy((X - mean) / std)
        with torch.no_grad():
            predicted = model(X_norm).numpy() * target_std + target_mean
        h_pred, b_pred = predicted[:, 0], predicted[:, 1]
        h_true = df["net_hit_benefit"].to_numpy(dtype=float)
        b_true = df["net_byte_hit_benefit"].to_numpy(dtype=float)
        s = df["object_size"].to_numpy(dtype=float)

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
            # Same sign convention as analyze_real_objectives.py's
            # sign_difference_pct: np.sign(0) == 0 is its own class, so a
            # true-zero vs. a nonzero prediction counts as a mismatch. At
            # write_weight=0 a large share of rows have u_true exactly 0
            # (feedback item 3's zero-label concern): those rows can NEVER
            # match, since a continuous model output is essentially never
            # exactly 0, which mechanically caps match_rate regardless of
            # model quality. Report both the all-rows number and a
            # nonzero-only number restricted to rows where the label
            # actually implies a preference, so the zero-driven floor is
            # visible rather than silently baked into one number.
            zero_mask = u_true == 0
            zero_pct = 100 * float(np.mean(zero_mask))
            nonzero_mask = ~zero_mask

            match_rate = float(np.mean(np.sign(u_pred) == np.sign(u_true)))
            match_rate_nonzero = (
                float(np.mean(np.sign(u_pred[nonzero_mask]) == np.sign(u_true[nonzero_mask])))
                if nonzero_mask.any() else float("nan")
            )
            auc = roc_auc(u_true > 0, u_pred)
            auc_nonzero = (
                roc_auc(u_true[nonzero_mask] > 0, u_pred[nonzero_mask])
                if nonzero_mask.any() else float("nan")
            )
            record = dict(
                cluster=cluster_name, preference=preference, write_weight=write_weight,
                samples=len(df), zero_utility_pct=zero_pct,
                match_rate=match_rate, match_rate_nonzero=match_rate_nonzero,
                auc=auc, auc_nonzero=auc_nonzero,
                true_admit_pct=100 * float(np.mean(u_true > 0)),
                pred_admit_pct=100 * float(np.mean(u_pred > 0)),
            )
            records.append(record)
            print(
                f"{cluster_name} [{preference}, ww={write_weight}]: "
                f"zero_utility={zero_pct:.1f}% "
                f"match_rate={match_rate:.4f} (nonzero-only={match_rate_nonzero:.4f}) "
                f"auc={auc:.4f} (nonzero-only={auc_nonzero:.4f}) "
                f"true_admit={record['true_admit_pct']:.1f}% "
                f"pred_admit={record['pred_admit_pct']:.1f}%",
                flush=True,
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
