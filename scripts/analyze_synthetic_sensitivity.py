#!/usr/bin/env python3
"""Per-feature sensitivity of the synthetic MLP, train vs. churn-val traces.

Group 2 item E (decision_log.md Finding 21.B / 25): churn generalization
fails (frequency_2 beats the frozen predictor once the workload churns),
but a local correlation check (no torch needed, see the decision log)
already ruled out the A/B/C mechanism for this case -- unlike cluster10's
historical_frequency, no feature's normalized range collapses under churn,
and no correlation sign flips between train and churn-val. What *does*
shift is relative magnitude: historical_frequency's correlation with
net_hit_benefit weakens under churn (+0.172 -> +0.051) while
recent_frequency's and decayed_frequency's strengthen (+0.091 -> +0.140,
+0.078 -> +0.122) -- consistent with churn making "recent" behavior more
informative than "historical" behavior, which a model trained only on
stable (non-churn) traces never had to learn.

This script checks that hypothesis against the model's own learned
weights, the same closed-form-Jacobian method as
analyze_model_sensitivity.py: does the synthetic model lean more heavily
on historical_frequency than on recent_frequency/decayed_frequency,
relative to what each dataset's own correlations suggest it should?

Run from the repository root (needs torch -- Great Lakes):
    PYTHONPATH=src python scripts/analyze_synthetic_sensitivity.py
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.learned import NumpyMLP, load_mlp_checkpoint

CHECKPOINT_PATH = Path("models/mlp_multioutput_v1.pt")
DATASETS = {
    "train_nochurn": "dataset/experiments/train/*.csv",
    "val_churn": "dataset/experiments_churn/val/*.csv",
}
OUT_PATH = Path("results/real_trace/synthetic_sensitivity.csv")
TARGET_NAMES = ["net_hit_benefit", "net_byte_hit_benefit"]


def per_sample_jacobian(mlp: NumpyMLP, x_norm: np.ndarray) -> np.ndarray:
    preact = x_norm @ mlp.w1.T + mlp.b1
    relu_mask = (preact > 0).astype(np.float32)
    return np.einsum("nh,kh,hj->nkj", relu_mask, mlp.w2, mlp.w1)


def load_glob(pattern: str, feature_names: list[str]) -> np.ndarray:
    frames = [pd.read_csv(p, usecols=feature_names) for p in sorted(glob.glob(pattern))]
    if not frames:
        raise FileNotFoundError(f"No CSVs matched {pattern}")
    return pd.concat(frames, ignore_index=True)[feature_names].to_numpy(dtype=np.float32)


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
    for dataset_name, pattern in DATASETS.items():
        X = load_glob(pattern, feature_names)
        x_norm = (X - mean) / std
        jac = per_sample_jacobian(mlp, x_norm)
        mean_abs_sensitivity = np.mean(np.abs(jac), axis=0)
        x_norm_range = x_norm.max(axis=0) - x_norm.min(axis=0)

        print(f"\n{dataset_name} (n={len(X):,}):")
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
                    "dataset": dataset_name,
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
