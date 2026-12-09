#!/usr/bin/env python3
"""Why did GBDT swap which target transfers to cluster10? (Finding 34)

The MLP's hit-benefit AUC on cluster10 was catastrophically backwards
(0.056) and its byte-benefit AUC was excellent (0.970); GBDT inverts this
almost exactly (0.977 / 0.126). Finding 34's working hypothesis, NOT yet
confirmed: GBDT trains the two targets as fully independent boosters (no
shared trunk, no leakage either way, unlike the MLP). cluster3's own
byte-benefit target has no feature correlating above 0.04 with it
(Finding 26) -- the least-structured target on the training cluster --
so the independent byte-booster may be leaning on noisier, less
transferable splits. cluster3's hit-benefit target has a real local bump
at the very bottom of its own frequency range (Finding 26's bucket table:
freq in [0,3] -> +0.137) that a tree's piecewise splits can resolve more
precisely than the MLP's smooth global weight.

This script checks that hypothesis two ways, the same spirit as
Diagnostic #3 (analyze_model_sensitivity.py) but using methods that make
sense for a tree ensemble rather than a closed-form Jacobian:

1. Permutation importance, scored by AUC (consistent with every other
   AUC number in this project -- sklearn.metrics.roc_auc_score on
   (target > 0) vs. predicted value), computed SEPARATELY on each
   cluster's own rows. This is the GBDT analog of Diagnostic #3's
   per-cluster "effective swing" -- it directly shows which features the
   model's ACCURACY depends on, per cluster, not just overall.
2. Partial dependence of historical_frequency (zoomed into the low range,
   where the hypothesis says the action is) for the hit-benefit model,
   and of object_size for the byte-benefit model -- shows the actual
   learned SHAPE, not just an importance ranking.

Run from the repository root (needs sklearn -- Great Lakes):
    PYTHONPATH=src python scripts/analyze_gbdt_importance.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import roc_auc_score

from cache_research.gbdt_model import load_gbdt_checkpoint, TARGETS

CHECKPOINT_PATH = Path("models/gbdt_real_multioutput_v1.joblib")
LABEL_CSVS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
IMPORTANCE_OUT = Path("results/real_trace/gbdt_permutation_importance.csv")
PDP_OUT = Path("results/real_trace/gbdt_partial_dependence.csv")
SEED = 42
N_REPEATS = 10


def auc_scorer(estimator, X, y):
    y_bin = (y > 0).astype(int)
    if len(np.unique(y_bin)) < 2:
        return float("nan")
    return roc_auc_score(y_bin, estimator.predict(X))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    args = parser.parse_args()

    checkpoint = load_gbdt_checkpoint(args.checkpoint)
    models = checkpoint["models"]
    feature_names = checkpoint["feature_names"]

    importance_records = []
    for cluster_name, csv_path in LABEL_CSVS.items():
        df = pd.read_csv(csv_path)
        X = df[feature_names].to_numpy(dtype=np.float64)
        print(f"\n=== {cluster_name} (n={len(df):,}) ===")
        for target in TARGETS:
            y = df[target].to_numpy(dtype=np.float64)
            model = models[target]
            baseline_auc = auc_scorer(model, X, y)
            result = permutation_importance(
                model, X, y, scoring=auc_scorer,
                n_repeats=N_REPEATS, random_state=SEED,
            )
            print(f"  {target} (baseline AUC={baseline_auc:.4f}):")
            order = np.argsort(result.importances_mean)[::-1]
            for i in order:
                feat = feature_names[i]
                mean, std = result.importances_mean[i], result.importances_std[i]
                print(f"    {feat:25s} AUC_drop={mean:+.4f} (std={std:.4f})")
                importance_records.append({
                    "cluster": cluster_name,
                    "target": target,
                    "feature": feat,
                    "baseline_auc": baseline_auc,
                    "auc_drop_mean": mean,
                    "auc_drop_std": std,
                })

    IMPORTANCE_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(importance_records).to_csv(IMPORTANCE_OUT, index=False)
    print(f"\nWrote {IMPORTANCE_OUT}")

    # Partial dependence: does the hit-benefit model really spike at
    # historical_frequency==0 the way the hypothesis predicts? Does the
    # byte-benefit model actually use object_size at all?
    cluster3_df = pd.read_csv(LABEL_CSVS["cluster3"])
    X3 = cluster3_df[feature_names].to_numpy(dtype=np.float64)
    freq_idx = feature_names.index("historical_frequency")
    size_idx = feature_names.index("object_size")

    pdp_records = []
    print("\n=== Partial dependence: historical_frequency, hit-benefit model (low range) ===")
    # percentiles=(0.0, 0.02) degenerates: 8.56% of cluster3's rows already
    # have historical_frequency==0, so the 0th-2nd percentile window is a
    # single repeated value and sklearn refuses to build a grid from it.
    # (0.0, 0.5) actually spans raw values 0-37ish (checked directly against
    # this CSV) -- still "low range" relative to the training max (20,489).
    pd_result = partial_dependence(
        models["net_hit_benefit"], X3, features=[freq_idx],
        grid_resolution=50, percentiles=(0.0, 0.5),
    )
    grid = pd_result["grid_values"][0]
    avg = pd_result["average"][0]
    for g, a in zip(grid, avg):
        print(f"  historical_frequency={g:8.2f} -> predicted net_hit_benefit={a:+.4f}")
        pdp_records.append({
            "model": "net_hit_benefit", "feature": "historical_frequency",
            "grid_value": float(g), "predicted": float(a),
        })

    print("\n=== Partial dependence: object_size, byte-benefit model ===")
    pd_result = partial_dependence(
        models["net_byte_hit_benefit"], X3, features=[size_idx],
        grid_resolution=50,
    )
    grid = pd_result["grid_values"][0]
    avg = pd_result["average"][0]
    for g, a in zip(grid, avg):
        print(f"  object_size={g:8.1f} -> predicted net_byte_hit_benefit={a:+.4f}")
        pdp_records.append({
            "model": "net_byte_hit_benefit", "feature": "object_size",
            "grid_value": float(g), "predicted": float(a),
        })

    PDP_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pdp_records).to_csv(PDP_OUT, index=False)
    print(f"\nWrote {PDP_OUT}")


if __name__ == "__main__":
    main()
