#!/usr/bin/env python3
"""Train the GBDT consequence predictor on POOLED real-trace labels.

Pooled-training experiment, GBDT counterpart to
scripts/train_real_pooled.py (decision_log.md Finding 31/32, run for the
MLP). Same motivation: Finding 28 traced cluster45's mediocre
byte-benefit AUC to underfit size-sensitivity from cluster3-only
training; this tests whether pooling in cluster45's clean, strong
size-byte relationship helps the GBDT the way it partially helped the
MLP (Finding 32: real but mixed result -- B/C improved, A untouched,
modest cost to cluster3).

Same trade-off as the pooled MLP run, already decided with the user:
pooling cluster3+cluster45 into training leaves only cluster10 as a
genuinely held-out cluster for RQ3, down from two.

Mirrors scripts/train_real_gbdt.py otherwise (same model, no feature
normalization, same validation-split-from-training-data discipline).
Writes to a SEPARATE checkpoint (models/gbdt_real_multioutput_pooled_v1.joblib)
-- does not touch the single-cluster GBDT (Finding 33/34).

Run from the repository root:
    PYTHONPATH=src python scripts/train_real_gbdt_pooled.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.gbdt_model import fit_gbdt_models, save_gbdt_checkpoint, TARGETS

SEED = 42
TRAIN_CSVS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
# Only cluster10 remains held-out -- see the trade-off note above.
CHECK_CSVS = {
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
}
OUTPUT_PATH = Path("models/gbdt_real_multioutput_pooled_v1.joblib")
VAL_FRACTION = 0.15
# Same exclusion as train_real_gbdt.py/train_real_pooled.py, same reason.
METADATA = {"trace_position", "object_id", "cache_capacity", *TARGETS}


def completeness_label(df, cluster_name, target_window=500_000, horizon=500):
    max_labelable_position = target_window - horizon - 1
    last_position = int(df["trace_position"].max())
    if last_position >= max_labelable_position:
        return f"{cluster_name} (complete, {target_window:,}-request window)"
    return (
        f"{cluster_name} (PARTIAL, {last_position + 1:,}/"
        f"{target_window:,}-request window -- illustrative only)"
    )


def report_metrics(split_name, models, X, y, target_mean):
    constant = np.broadcast_to(target_mean, y.shape)
    print(f"\n{split_name} metrics (original label units):")
    rmses = []
    for idx, name in enumerate(TARGETS):
        prediction = models[name].predict(X)
        print(f"  {name}:")
        for label, output in (("Constant", constant[:, idx]), ("GBDT", prediction)):
            error = output - y[:, idx]
            mae = np.mean(np.abs(error))
            rmse = np.sqrt(np.mean(error ** 2))
            print(f"    {label:10s} MAE={mae:.4f}  RMSE={rmse:.4f}")
            if label == "GBDT":
                rmses.append(float(rmse))
    return rmses


def main():
    np.random.seed(SEED)

    pooled_frames = []
    for name, path in TRAIN_CSVS.items():
        df = pd.read_csv(path)
        df["_source_cluster"] = name
        pooled_frames.append(df)
        print(f"Loaded {name}: {completeness_label(df, name)}, {len(df):,} rows")
    full_train_df = pd.concat(pooled_frames, ignore_index=True)

    extra_check_dfs = {name: pd.read_csv(path) for name, path in CHECK_CSVS.items()}

    feature_names = [
        c for c in full_train_df.columns if c not in METADATA and c != "_source_cluster"
    ]
    if len(feature_names) != 9:
        raise ValueError(f"Expected 9 features (cache_capacity excluded); got {feature_names}")
    for name, df in extra_check_dfs.items():
        if set(df.columns) != set(full_train_df.columns) - {"_source_cluster"}:
            raise ValueError(f"Pooled train and {name} columns differ")

    # Same discipline as train_real_pooled.py: plain random split over the
    # pooled rows, not stratified by source cluster -- not needed given
    # the two clusters' sizes (133,153 / 324,879).
    shuffled_idx = np.random.RandomState(SEED).permutation(len(full_train_df))
    n_val = int(round(len(full_train_df) * VAL_FRACTION))
    val_idx, train_idx = shuffled_idx[:n_val], shuffled_idx[n_val:]
    train_df = full_train_df.iloc[train_idx].reset_index(drop=True)
    val_df = full_train_df.iloc[val_idx].reset_index(drop=True)

    for split_name, split_df in (("train", train_df), ("val", val_df)):
        counts = split_df["_source_cluster"].value_counts().to_dict()
        print(f"{split_name} split source-cluster counts: {counts}")

    X_train = train_df[feature_names].to_numpy(dtype=np.float64)
    X_val = val_df[feature_names].to_numpy(dtype=np.float64)
    y_train = train_df[TARGETS].to_numpy(dtype=np.float64)
    y_val = val_df[TARGETS].to_numpy(dtype=np.float64)

    train_label = f"cluster3+cluster45 pooled train split, {1 - VAL_FRACTION:.0%}"
    val_label = f"cluster3+cluster45 pooled val split, {VAL_FRACTION:.0%} held out"
    print(f"Train ({train_label}): {len(X_train):,} samples")
    print(f"Validation ({val_label}): {len(X_val):,} samples")
    for name, df in extra_check_dfs.items():
        print(f"Held-out check ({completeness_label(df, name)}): {len(df):,} samples")

    import time
    start = time.perf_counter()
    models = fit_gbdt_models(X_train, y_train, seed=SEED)
    training_seconds = time.perf_counter() - start
    for name, model in models.items():
        print(f"{name}: {model.n_iter_} boosting iterations (early-stopped)")
    print(f"Training time: {training_seconds:.2f} seconds")

    target_mean = y_train.mean(axis=0, keepdims=True)

    report_metrics(f"Training ({train_label})", models, X_train, y_train, target_mean)
    report_metrics(f"Validation ({val_label})", models, X_val, y_val, target_mean)
    for name, df in extra_check_dfs.items():
        X_extra = df[feature_names].to_numpy(dtype=np.float64)
        y_extra = df[TARGETS].to_numpy(dtype=np.float64)
        report_metrics(f"Held-out check ({completeness_label(df, name)})", models, X_extra, y_extra, target_mean)

    save_gbdt_checkpoint(
        OUTPUT_PATH,
        models,
        feature_names,
        seed=SEED,
        training_seconds=training_seconds,
        train_source=train_label,
        val_source=val_label,
        feature_set="baseline",
        pooled_training_clusters=list(TRAIN_CSVS),
    )
    print(f"\nModel saved to {OUTPUT_PATH}")
    print(
        "NOTE: pooled-training experiment -- trained on cluster3+cluster45, "
        "only cluster10 remains genuinely held-out. Not the same RQ3 "
        "evidence base as the single-cluster GBDT (see decision_log.md "
        "Finding 31 for the MLP equivalent of this trade-off)."
    )


if __name__ == "__main__":
    main()
