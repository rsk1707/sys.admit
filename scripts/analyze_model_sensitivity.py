#!/usr/bin/env python3
"""Per-feature sensitivity of the trained MLP, per cluster, per output head.

Group 2 diagnostic (decision_log.md Finding 26, Diagnostic 1): local
analysis of the label CSVs already showed that cluster3's normalization
crushes cluster10's historical_frequency range to a 0.0012-wide sliver
(vs. a training range of 23.19), and that eviction_victim_bytes/frequency
are exactly 0.0 for every cluster10 row. This script checks the other half
of that story directly from the model's own learned weights: does the
model actually rely on historical_frequency for net_hit_benefit, and on
object_size for net_byte_hit_benefit, as the correlation data suggests?

Closed-form, not autograd: the network is Linear -> ReLU -> Linear, so for
sample n, d(output_k)/d(x_norm_j) = sum_h w2[k,h] * relu_mask[n,h] * w1[h,j]
-- exact, and cheap to vectorize over all samples and hidden units at once.

Reports, per cluster x feature x output head:
  - mean |sensitivity| in NORMALIZED input units (the scale the model
    actually operates in) -- a global property of the learned function
    near that cluster's data, independent of how compressed the range is.
  - the actual range of normalized feature values that cluster's rows
    occupy (x_norm_max - x_norm_min) -- this is what Finding 26 showed is
    crushed for cluster10's frequency features.
  - effective_output_swing = sensitivity x range -- a first-order estimate
    of how much that feature can actually move the output on that
    cluster's real data (sensitivity alone is misleading without this;
    range alone is Finding 26's existing diagnostic).

Run from the repository root (needs torch -- Great Lakes):
    PYTHONPATH=src python scripts/analyze_model_sensitivity.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.learned import NumpyMLP, load_mlp_checkpoint

CHECKPOINT_PATH = Path("models/mlp_real_multioutput_v1.pt")
LABEL_CSVS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
OUT_PATH = Path("results/real_trace/model_sensitivity.csv")
TARGET_NAMES = ["net_hit_benefit", "net_byte_hit_benefit"]


def per_sample_jacobian(mlp: NumpyMLP, x_norm: np.ndarray) -> np.ndarray:
    """Return d(output)/d(x_norm), shape (n_samples, n_outputs, n_features)."""
    preact = x_norm @ mlp.w1.T + mlp.b1  # (n, hidden)
    relu_mask = (preact > 0).astype(np.float32)  # (n, hidden)
    # For each output k: (relu_mask * w2[k]) @ w1 -> (n, input_dim)
    jac = np.einsum("nh,kh,hj->nkj", relu_mask, mlp.w2, mlp.w1)
    return jac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    _, checkpoint = load_mlp_checkpoint(args.checkpoint)
    mlp = NumpyMLP(checkpoint)
    feature_names = checkpoint["feature_names"]
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)

    records = []
    for cluster_name, csv_path in LABEL_CSVS.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing label CSV for {cluster_name}: {csv_path}")
        df = pd.read_csv(csv_path)
        X = df[feature_names].to_numpy(dtype=np.float32)
        x_norm = (X - mean) / std

        jac = per_sample_jacobian(mlp, x_norm)  # (n, 2, 9)
        mean_abs_sensitivity = np.mean(np.abs(jac), axis=0)  # (2, 9)
        x_norm_range = x_norm.max(axis=0) - x_norm.min(axis=0)  # (9,)

        print(f"\n{cluster_name} (n={len(df):,}):")
        for k, target_name in enumerate(TARGET_NAMES):
            print(f"  {target_name}:")
            for j, feat in enumerate(feature_names):
                sensitivity = float(mean_abs_sensitivity[k, j])
                rng = float(x_norm_range[j])
                swing = sensitivity * rng
                print(
                    f"    {feat:25s} sensitivity={sensitivity:10.5f} "
                    f"x_norm_range={rng:10.4f} effective_swing={swing:10.5f}"
                )
                records.append({
                    "cluster": cluster_name,
                    "target": target_name,
                    "feature": feat,
                    "mean_abs_sensitivity": sensitivity,
                    "x_norm_range": rng,
                    "effective_output_swing": swing,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
