#!/usr/bin/env python3
"""Decision-level evaluation + Checkpoint 2 AUC hygiene diagnostics.

Professor feedback:
  - Report label class balance per cluster.
  - Report AUC of frequency alone as a one-feature predictor.
  - Handle zero labels the same way in every AUC (nonzero-only primary).
  - Optional byte proxy: ΔB̂ = ΔĤ * size.

Model-experimentation branch (decision_log.md Finding 33, extended for
MMoE): --model-type {mlp,gbdt,mmoe} swaps which checkpoint format and
prediction function are used; everything else (AUC, match-rate,
oracle-tau diagnostics) is identical so numbers are directly comparable
across architectures.

Run from the repository root:
    PYTHONPATH=src python scripts/evaluate_decisions.py
    PYTHONPATH=src python scripts/evaluate_decisions.py --byte-proxy
    PYTHONPATH=src python scripts/evaluate_decisions.py --model-type gbdt \\
        --checkpoint models/gbdt_real_multioutput_v1.joblib \\
        --out results/real_trace/real_decision_evaluation_gbdt.csv \\
        --diag-out results/real_trace/real_label_auc_diagnostics_gbdt.csv
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.features import with_derived_features
from cache_research.gbdt_model import (
    load_gbdt_checkpoint,
    predict_consequences_gbdt,
)
from cache_research.learned import (
    calibrate_utility_threshold,
    fit_real_scales,
    load_mlp_checkpoint,
    predict_consequences,
)
from cache_research.mmoe_model import load_mmoe_checkpoint

CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
CLUSTER3_LABELS = Path("results/real_trace/cluster3_horizon500.csv")
LABEL_CSVS = {
    "cluster3": CLUSTER3_LABELS,
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
    "cluster49": Path("results/real_trace/cluster49_horizon500.csv"),
    "cluster50": Path("results/real_trace/cluster50_horizon500.csv"),
    "cluster53": Path("results/real_trace/cluster53_horizon500.csv"),
}
OUT_PATH = Path("results/real_trace/real_decision_evaluation.csv")
DIAG_PATH = Path("results/real_trace/real_label_auc_diagnostics.csv")

PREFERENCES = {"hits": (1.0, 0.0), "bytes": (0.0, 1.0), "balanced": (0.5, 0.5)}
WRITE_WEIGHTS = (0.0, 1.0)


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


def class_balance(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    n = len(values)
    n_pos = int(np.sum(values > 0))
    n_neg = int(np.sum(values < 0))
    n_zero = int(np.sum(values == 0))
    return {
        "n": n,
        "pos": n_pos,
        "neg": n_neg,
        "zero": n_zero,
        "pos_pct": 100 * n_pos / n if n else float("nan"),
        "neg_pct": 100 * n_neg / n if n else float("nan"),
        "zero_pct": 100 * n_zero / n if n else float("nan"),
    }


def auc_pair(y_score: np.ndarray, y_label: np.ndarray) -> tuple[float, float]:
    """Return (auc_all_rows with zeros as negative, auc_nonzero_only).

    Zero-label handling is identical for every scorer: all-rows treats
    label==0 as the negative class; nonzero-only drops zeros entirely.
    """
    y_label = np.asarray(y_label, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    auc_all = roc_auc(y_label > 0, y_score)
    nonzero = y_label != 0
    auc_nz = roc_auc(y_label[nonzero] > 0, y_score[nonzero]) if nonzero.any() else float("nan")
    return auc_all, auc_nz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=["mlp", "gbdt", "mmoe"], default="mlp")
    parser.add_argument("--byte-proxy", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--diag-out", type=Path, default=DIAG_PATH)
    args = parser.parse_args()

    if args.model_type == "gbdt":
        checkpoint_path = args.checkpoint or Path("models/gbdt_real_multioutput_v1.joblib")
        checkpoint = load_gbdt_checkpoint(checkpoint_path)
        predict_fn = lambda X: predict_consequences_gbdt(checkpoint, X)
    elif args.model_type == "mmoe":
        checkpoint_path = args.checkpoint or Path("models/mmoe_real_multioutput_v1.pt")
        model, checkpoint = load_mmoe_checkpoint(checkpoint_path)
        predict_fn = lambda X: predict_consequences(checkpoint, model, X)
    else:
        checkpoint_path = args.checkpoint or CHECKPOINT_PATH
        model, checkpoint = load_mlp_checkpoint(checkpoint_path)
        predict_fn = lambda X: predict_consequences(checkpoint, model, X)
    feature_names = checkpoint["feature_names"]
    scales = fit_real_scales(CLUSTER3_LABELS)
    print(f"model_type={args.model_type} checkpoint={checkpoint_path} scales={scales} byte_proxy={args.byte_proxy}")

    records = []
    diagnostics = []

    for cluster_name, csv_path in LABEL_CSVS.items():
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing label CSV for {cluster_name}: {csv_path}\n"
                "See docs/HANDOFF_SRI.md for required artifacts."
            )
        df = with_derived_features(pd.read_csv(csv_path))
        h_true = df["net_hit_benefit"].to_numpy(dtype=float)
        b_true = df["net_byte_hit_benefit"].to_numpy(dtype=float)
        s = df["object_size"].to_numpy(dtype=float)
        freq = df["historical_frequency"].to_numpy(dtype=float)

        h_bal = class_balance(h_true)
        b_bal = class_balance(b_true)
        print(
            f"\n{cluster_name} label balance: "
            f"hit pos/neg/zero={h_bal['pos_pct']:.1f}/{h_bal['neg_pct']:.1f}/{h_bal['zero_pct']:.1f}% | "
            f"byte pos/neg/zero={b_bal['pos_pct']:.1f}/{b_bal['neg_pct']:.1f}/{b_bal['zero_pct']:.1f}%",
            flush=True,
        )

        # Frequency-alone AUC (same zero handling as model AUCs).
        freq_hit_all, freq_hit_nz = auc_pair(freq, h_true)
        freq_byte_all, freq_byte_nz = auc_pair(freq, b_true)
        print(
            f"  frequency-alone AUC hits: all={freq_hit_all:.4f} nonzero={freq_hit_nz:.4f} | "
            f"bytes: all={freq_byte_all:.4f} nonzero={freq_byte_nz:.4f}",
            flush=True,
        )
        diagnostics.append({
            "cluster": cluster_name,
            "target": "net_hit_benefit",
            **{f"label_{k}": v for k, v in h_bal.items()},
            "frequency_auc_all": freq_hit_all,
            "frequency_auc_nonzero": freq_hit_nz,
        })
        diagnostics.append({
            "cluster": cluster_name,
            "target": "net_byte_hit_benefit",
            **{f"label_{k}": v for k, v in b_bal.items()},
            "frequency_auc_all": freq_byte_all,
            "frequency_auc_nonzero": freq_byte_nz,
        })

        X = df[feature_names].to_numpy(dtype=np.float32)
        h_pred, b_pred_model = predict_fn(X)
        b_pred = h_pred * s if args.byte_proxy else b_pred_model

        # Target-level AUC (helps vs not), independent of preference weights.
        hit_auc_all, hit_auc_nz = auc_pair(h_pred, h_true)
        byte_auc_all, byte_auc_nz = auc_pair(b_pred, b_true)
        diagnostics[-2].update({
            "model_auc_all": hit_auc_all,
            "model_auc_nonzero": hit_auc_nz,
            "byte_proxy": args.byte_proxy,
        })
        diagnostics[-1].update({
            "model_auc_all": byte_auc_all,
            "model_auc_nonzero": byte_auc_nz,
            "byte_proxy": args.byte_proxy,
        })
        print(
            f"  model AUC hits: all={hit_auc_all:.4f} nonzero={hit_auc_nz:.4f} | "
            f"bytes: all={byte_auc_all:.4f} nonzero={byte_auc_nz:.4f}",
            flush=True,
        )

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
            zero_mask = u_true == 0
            nonzero_mask = ~zero_mask
            match_rate = float(np.mean(np.sign(u_pred) == np.sign(u_true)))
            match_rate_nonzero = (
                float(np.mean(np.sign(u_pred[nonzero_mask]) == np.sign(u_true[nonzero_mask])))
                if nonzero_mask.any() else float("nan")
            )
            auc_all, auc_nz = auc_pair(u_pred, u_true)
            # Oracle per-cluster threshold (Finding 22, item 3): match_rate at
            # threshold=0 conflates "the ranking is bad" with "the threshold
            # is wrong for this cluster" (Finding 15.2: cluster10 balanced
            # ranks at AUC=0.9993 but admits ~100% at threshold=0). This is a
            # diagnostic upper bound only -- it calibrates tau using this
            # cluster's OWN true labels, which a deployed, non-retrained
            # policy would not have. It isolates ranking quality from
            # threshold choice; it is not a proposed deployment procedure.
            oracle_tau = calibrate_utility_threshold(u_pred, u_true)
            match_rate_oracle_tau = float(np.mean(
                (u_pred > oracle_tau) == (u_true > 0)
            ))
            record = dict(
                cluster=cluster_name, preference=preference, write_weight=write_weight,
                byte_proxy=args.byte_proxy, samples=len(df),
                zero_utility_pct=100 * float(np.mean(zero_mask)),
                match_rate=match_rate, match_rate_nonzero=match_rate_nonzero,
                auc=auc_all, auc_nonzero=auc_nz,
                true_admit_pct=100 * float(np.mean(u_true > 0)),
                pred_admit_pct=100 * float(np.mean(u_pred > 0)),
                oracle_tau=oracle_tau,
                match_rate_oracle_tau=match_rate_oracle_tau,
                pred_admit_pct_oracle_tau=100 * float(np.mean(u_pred > oracle_tau)),
            )
            records.append(record)
            print(
                f"  [{preference}, ww={write_weight}]: "
                f"match={match_rate:.4f}/{match_rate_nonzero:.4f} "
                f"auc={auc_all:.4f}/{auc_nz:.4f} "
                f"true_admit={record['true_admit_pct']:.1f}% "
                f"pred_admit={record['pred_admit_pct']:.1f}% "
                f"match@oracle_tau={match_rate_oracle_tau:.4f} "
                f"pred_admit@oracle_tau={record['pred_admit_pct_oracle_tau']:.1f}%",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)
    pd.DataFrame(diagnostics).to_csv(args.diag_out, index=False)
    print(f"\nWrote {args.out}")
    print(f"Wrote {args.diag_out}")


if __name__ == "__main__":
    main()
