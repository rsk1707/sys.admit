#!/usr/bin/env python3
"""Train a GBDT consequence predictor on real Twitter-trace labels.

Model-experimentation branch (decision_log.md Finding 33): same training
data and held-out-cluster discipline as scripts/train_real.py (cluster3
only, 15% of cluster3's own rows held out for early-stopping validation,
cluster10 and cluster45 both genuinely unseen) -- the only thing that
changes is the model architecture, so any difference in the downstream
numbers is attributable to that, not to a different training setup.

No feature normalization -- HistGradientBoostingRegressor splits on raw
feature values, which is the whole point of trying this (Finding 26:
the MLP's cluster10 failure traced to z-score normalization crushing
historical_frequency's range).

--feature-set first_sighting (Finding 36 fix attempt): adds
is_first_sighting (derived from historical_frequency==0, no label
regeneration needed) to separate "never seen before" from "seen long
ago" -- time_since_last_access's shared sentinel value for both was
Finding 36's confirmed cause of cluster10's byte-benefit AUC collapsing
to 0.126. Writes to a separate checkpoint so the baseline stays intact.

Run from the repository root:
    PYTHONPATH=src python scripts/train_real_gbdt.py
    PYTHONPATH=src python scripts/train_real_gbdt.py --feature-set first_sighting
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cache_research.features import with_derived_features
from cache_research.gbdt_model import fit_gbdt_models, save_gbdt_checkpoint, TARGETS

SEED = 42
TRAIN_CSV = Path("results/real_trace/cluster3_horizon500.csv")
CHECK_CSVS = {
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
VAL_FRACTION = 0.15
# Same exclusion as train_real.py, for the same reason (constant within
# a single-capacity trace, catastrophic across clusters) -- keep the
# feature set identical to the MLP baseline for a clean comparison.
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
        for label, output in (
            ("Constant", constant[:, idx]),
            ("GBDT", prediction),
        ):
            error = output - y[:, idx]
            mae = np.mean(np.abs(error))
            rmse = np.sqrt(np.mean(error ** 2))
            print(f"    {label:10s} MAE={mae:.4f}  RMSE={rmse:.4f}")
            if label == "GBDT":
                rmses.append(float(rmse))
    return rmses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-set", choices=["baseline", "first_sighting"], default="baseline",
    )
    args = parser.parse_args()
    np.random.seed(SEED)

    full_train_df = pd.read_csv(TRAIN_CSV)
    extra_check_dfs = {name: pd.read_csv(path) for name, path in CHECK_CSVS.items()}

    if args.feature_set == "first_sighting":
        full_train_df = with_derived_features(full_train_df)
        extra_check_dfs = {name: with_derived_features(df) for name, df in extra_check_dfs.items()}
        output_path = Path("models/gbdt_real_multioutput_firstsighting_v1.joblib")
        expected_n_features = 10
    else:
        output_path = Path("models/gbdt_real_multioutput_v1.joblib")
        expected_n_features = 9

    feature_names = [c for c in full_train_df.columns if c not in METADATA]
    if len(feature_names) != expected_n_features:
        raise ValueError(
            f"Expected {expected_n_features} features (cache_capacity excluded); got {feature_names}"
        )
    for name, df in extra_check_dfs.items():
        if set(df.columns) != set(full_train_df.columns):
            raise ValueError(f"Train and {name} columns differ")

    shuffled_idx = np.random.RandomState(SEED).permutation(len(full_train_df))
    n_val = int(round(len(full_train_df) * VAL_FRACTION))
    val_idx, train_idx = shuffled_idx[:n_val], shuffled_idx[n_val:]
    train_df = full_train_df.iloc[train_idx].reset_index(drop=True)
    val_df = full_train_df.iloc[val_idx].reset_index(drop=True)

    X_train = train_df[feature_names].to_numpy(dtype=np.float64)
    X_val = val_df[feature_names].to_numpy(dtype=np.float64)
    y_train = train_df[TARGETS].to_numpy(dtype=np.float64)
    y_val = val_df[TARGETS].to_numpy(dtype=np.float64)

    cluster3_completeness = completeness_label(full_train_df, "cluster3")
    print(f"Source: {cluster3_completeness}")
    print(f"Train (cluster3 train split, {1 - VAL_FRACTION:.0%}): {len(X_train):,} samples")
    print(f"Validation (cluster3 val split, {VAL_FRACTION:.0%} held out): {len(X_val):,} samples")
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

    report_metrics("Training (cluster3 train split)", models, X_train, y_train, target_mean)
    report_metrics("Validation (cluster3 val split)", models, X_val, y_val, target_mean)
    for name, df in extra_check_dfs.items():
        X_extra = df[feature_names].to_numpy(dtype=np.float64)
        y_extra = df[TARGETS].to_numpy(dtype=np.float64)
        report_metrics(f"Held-out check ({completeness_label(df, name)})", models, X_extra, y_extra, target_mean)

    save_gbdt_checkpoint(
        output_path,
        models,
        feature_names,
        seed=SEED,
        training_seconds=training_seconds,
        train_source="cluster3 train split, 85%",
        val_source="cluster3 val split, 15% held out",
        feature_set=args.feature_set,
    )
    print(f"\nModel saved to {output_path}")
    print(
        "NOTE: proof-of-concept only -- one training cluster, same as the "
        "MLP baseline. Not a generalization claim; a comparison point for it."
    )


if __name__ == "__main__":
    main()
