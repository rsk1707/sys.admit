#!/usr/bin/env python3
"""Train an MMoE consequence predictor on real Twitter-trace labels.

Model-experimentation branch. Same training data and held-out-cluster
discipline as scripts/train_real.py and scripts/train_real_gbdt.py
(cluster3 only, 15% of cluster3's own rows held out for early-stopping
validation, cluster10 and cluster45 both genuinely unseen) -- the only
thing that changes is the model architecture, so any difference in the
downstream numbers is attributable to that, not to a different training
setup.

Motivation (decision_log.md Finding 28): the baseline MLP forces
net_hit_benefit and net_byte_hit_benefit through one shared hidden layer,
which Finding 28 identified as the mechanism behind uneven byte-benefit
transfer across clusters with different size-distribution shapes. MMoE
keeps a shared pool of experts (still "one shared representation", the
RQ1 claim) but gives each task its own gate, so the two targets can mix
the shared experts differently instead of being forced through one fixed
combination.

8 experts / expert_hidden=32 (~3-4k params) was the user's explicit
choice over a smaller 4x16 option matched closer to the baseline MLP's
770 params -- deliberately not apples-to-apples on parameter count, so
any improvement here is "does more capacity + gating help" conflated
together, not "does gating alone help at equal capacity." Flag this if
comparing directly against the baseline MLP's numbers in the final
report.

--feature-set first_sighting is included for script-structure consistency
with train_real.py / train_real_gbdt.py, but per decision_log.md Finding
38 it is NOT currently recommended: it was a confirmed no-op for GBDT and
a regression for the MLP. Default is "baseline"; do not switch this
without a specific reason tied to this architecture.

Run from the repository root:
    PYTHONPATH=src python scripts/train_real_mmoe.py
"""
import argparse
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cache_research.features import with_derived_features
from cache_research.mmoe_model import TARGETS, build_mmoe_model

SEED = 42
TRAIN_CSV = Path("results/real_trace/cluster3_horizon500.csv")
CHECK_CSVS = {
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
}
VAL_FRACTION = 0.15

# Same exclusion as train_real.py/train_real_gbdt.py, same reason: constant
# within a single-capacity trace, catastrophic across clusters.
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-set", choices=["baseline", "first_sighting"], default="baseline",
    )
    args = parser.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    full_train_df = pd.read_csv(TRAIN_CSV)
    extra_check_dfs = {name: pd.read_csv(path) for name, path in CHECK_CSVS.items()}

    if args.feature_set == "first_sighting":
        full_train_df = with_derived_features(full_train_df)
        extra_check_dfs = {name: with_derived_features(df) for name, df in extra_check_dfs.items()}
        output_path = Path("models/mmoe_real_multioutput_firstsighting_v1.pt")
        expected_n_features = 10
    else:
        output_path = Path("models/mmoe_real_multioutput_v1.pt")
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

    X_train = train_df[feature_names].to_numpy(dtype=np.float32)
    X_val = val_df[feature_names].to_numpy(dtype=np.float32)
    y_train = train_df[TARGETS].to_numpy(dtype=np.float32)
    y_val = val_df[TARGETS].to_numpy(dtype=np.float32)

    if not all(np.isfinite(a).all() for a in (X_train, X_val, y_train, y_val)):
        raise ValueError("Nonfinite values in features or labels")

    cluster3_completeness = completeness_label(full_train_df, "cluster3")
    train_label = f"cluster3 train split, {1 - VAL_FRACTION:.0%}"
    val_label = f"cluster3 val split, {VAL_FRACTION:.0%} held out"
    print(f"Source: {cluster3_completeness}")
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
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
            "feature_set": args.feature_set,
        },
        output_path,
    )
    print(f"\nModel saved to {output_path}")
    print(
        "NOTE: proof-of-concept only -- one training cluster (see completeness "
        "labels above for each cluster's actual window coverage). Not a "
        "generalization claim. ~3-4k params, not parameter-matched to the "
        "770-param baseline MLP (user's explicit choice)."
    )


if __name__ == "__main__":
    main()
