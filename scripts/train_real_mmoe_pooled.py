#!/usr/bin/env python3
"""Train the MMoE consequence predictor on POOLED real-trace labels.

MMoE counterpart to scripts/train_real_pooled.py (MLP) and
scripts/train_real_gbdt_pooled.py (GBDT) -- added to make the
single-cluster/pooled comparison symmetric across all three
architectures (decision_log.md Finding 42 flagged this as the one
missing cell in the comparison grid).

Same trade-off as both existing pooled scripts, already decided with
the user: pooling cluster3+cluster45 into training leaves only
cluster10 as a genuinely held-out cluster for RQ3.

Mirrors scripts/train_real_mmoe.py otherwise (same 8-expert/hidden=32
architecture, same hyperparameters, same feature exclusions). Writes to
a SEPARATE checkpoint (models/mmoe_real_multioutput_pooled_v1.pt) --
does not touch the single-cluster MMoE (Finding 39/41).

Run from the repository root:
    PYTHONPATH=src python scripts/train_real_mmoe_pooled.py
"""
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cache_research.mmoe_model import TARGETS, build_mmoe_model

SEED = 42
TRAIN_CSVS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
# Only cluster10 remains held-out -- see the trade-off note above.
CHECK_CSVS = {
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
}
OUTPUT_PATH = Path("models/mmoe_real_multioutput_pooled_v1.pt")
VAL_FRACTION = 0.15
METADATA = {"trace_position", "object_id", "cache_capacity", *TARGETS}

N_EXPERTS = 8
EXPERT_HIDDEN = 32
EPOCHS = 1000
PATIENCE = 50
LR = 1e-3
MIN_DELTA = 1e-5


def completeness_label(df, cluster_name, target_window=500_000, horizon=500):
    max_labelable_position = target_window - horizon - 1
    last_position = int(df["trace_position"].max())
    if last_position >= max_labelable_position:
        return f"{cluster_name} (complete, {target_window:,}-request window)"
    return (
        f"{cluster_name} (PARTIAL, {last_position + 1:,}/"
        f"{target_window:,}-request window -- illustrative only)"
    )


def report_metrics(split_name, model, X, y, target_names, target_mean, target_std):
    model.eval()
    with torch.no_grad():
        prediction = model(X).detach().cpu().numpy()
    actual = y.detach().cpu().numpy()

    prediction = prediction * target_std + target_mean
    actual = actual * target_std + target_mean
    constant = np.broadcast_to(target_mean, actual.shape)

    print(f"\n{split_name} metrics (original label units):")
    rmses = []
    for idx, name in enumerate(target_names):
        print(f"  {name}:")
        for label, output in (("Constant", constant), ("MMoE", prediction)):
            error = output[:, idx] - actual[:, idx]
            mae = np.mean(np.abs(error))
            rmse = np.sqrt(np.mean(error ** 2))
            print(f"    {label:10s} MAE={mae:.4f}  RMSE={rmse:.4f}")
            if label == "MMoE":
                rmses.append(float(rmse))
    return rmses


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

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

    shuffled_idx = np.random.RandomState(SEED).permutation(len(full_train_df))
    n_val = int(round(len(full_train_df) * VAL_FRACTION))
    val_idx, train_idx = shuffled_idx[:n_val], shuffled_idx[n_val:]
    train_df = full_train_df.iloc[train_idx].reset_index(drop=True)
    val_df = full_train_df.iloc[val_idx].reset_index(drop=True)

    for split_name, split_df in (("train", train_df), ("val", val_df)):
        counts = split_df["_source_cluster"].value_counts().to_dict()
        print(f"{split_name} split source-cluster counts: {counts}")

    X_train = train_df[feature_names].to_numpy(dtype=np.float32)
    X_val = val_df[feature_names].to_numpy(dtype=np.float32)
    y_train = train_df[TARGETS].to_numpy(dtype=np.float32)
    y_val = val_df[TARGETS].to_numpy(dtype=np.float32)

    if not all(np.isfinite(a).all() for a in (X_train, X_val, y_train, y_val)):
        raise ValueError("Nonfinite values in features or labels")

    train_label = f"cluster3+cluster45 pooled train split, {1 - VAL_FRACTION:.0%}"
    val_label = f"cluster3+cluster45 pooled val split, {VAL_FRACTION:.0%} held out"
    print(f"Train ({train_label}): {len(X_train):,} samples")
    print(f"Validation ({val_label}): {len(X_val):,} samples")
    for name, df in extra_check_dfs.items():
        print(f"Held-out check ({completeness_label(df, name)}): {len(df):,} samples")

    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    target_mean = y_train.mean(axis=0)
    target_std = y_train.std(axis=0)
    target_std[target_std < 1e-6] = 1.0

    X_train_t = torch.from_numpy((X_train - feature_mean) / feature_std)
    X_val_t = torch.from_numpy((X_val - feature_mean) / feature_std)
    y_train_t = torch.from_numpy((y_train - target_mean) / target_std)
    y_val_t = torch.from_numpy((y_val - target_mean) / target_std)

    model = build_mmoe_model(len(feature_names), N_EXPERTS, EXPERT_HIDDEN)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {parameter_count} ({N_EXPERTS} experts x hidden={EXPERT_HIDDEN})")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0

    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), y_val_t).item()

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:4d}/{EPOCHS} | train normalized MSE={loss.item():.5f} | "
                f"val normalized MSE={val_loss:.5f}",
                flush=True,
            )

        if wait >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    training_seconds = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("No model checkpoint selected")
    model.load_state_dict(best_state)
    model.eval()

    print(f"\nBest epoch: {best_epoch} | Best val normalized MSE: {best_val_loss:.6f}")
    print(f"Training time: {training_seconds:.2f} seconds")

    report_metrics(
        f"Training ({train_label})", model, X_train_t, y_train_t,
        TARGETS, target_mean, target_std,
    )
    report_metrics(
        f"Validation ({val_label})",
        model, X_val_t, y_val_t, TARGETS, target_mean, target_std,
    )
    for name, df in extra_check_dfs.items():
        X_extra = df[feature_names].to_numpy(dtype=np.float32)
        y_extra = df[TARGETS].to_numpy(dtype=np.float32)
        X_extra_t = torch.from_numpy((X_extra - feature_mean) / feature_std)
        y_extra_t = torch.from_numpy((y_extra - target_mean) / target_std)
        report_metrics(
            f"Held-out check ({completeness_label(df, name)})",
            model, X_extra_t, y_extra_t, TARGETS, target_mean, target_std,
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            },
            "feature_names": feature_names,
            "target_names": TARGETS,
            "mean": torch.from_numpy(feature_mean),
            "std": torch.from_numpy(feature_std),
            "target_mean": torch.from_numpy(target_mean),
            "target_std": torch.from_numpy(target_std),
            "input_dim": len(feature_names),
            "n_experts": N_EXPERTS,
            "expert_hidden": EXPERT_HIDDEN,
            "horizon": 500,
            "continuation": "FrequencyThreshold(3)",
            "best_epoch": best_epoch,
            "val_normalized_mse": best_val_loss,
            "train_source": train_label,
            "val_source": val_label,
            "seed": SEED,
            "training_seconds": training_seconds,
            "parameter_count": parameter_count,
            "feature_set": "baseline",
            "pooled_training_clusters": list(TRAIN_CSVS),
        },
        OUTPUT_PATH,
    )
    print(f"\nModel saved to {OUTPUT_PATH}")
    print(
        "NOTE: pooled-training experiment -- trained on cluster3+cluster45, "
        "only cluster10 remains genuinely held-out. Not the same RQ3 "
        "evidence base as the single-cluster MMoE (Finding 39/41)."
    )


if __name__ == "__main__":
    main()
