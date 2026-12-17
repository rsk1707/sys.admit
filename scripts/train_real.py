#!/usr/bin/env python3
"""Train a consequence-prediction MLP on real Twitter-trace labels.

Proof-of-concept only: trains on cluster3's real labels and checks against
cluster10 and cluster45. With exactly one training cluster, this is NOT a
generalization claim -- it is an illustrative check that the same
architecture and training recipe used on synthetic data (scripts/train.py)
produces a sane model on real labels.

Completeness of each cluster's window (complete vs. still-partial, e.g.
if a label-generation job is walltime-capped mid-run) is detected from the
actual data at runtime, not hardcoded -- see completeness_label() below.

Mirrors scripts/train.py's model, normalization, and training loop exactly,
using the same hyperparameters actually used for the checkpoint report
(epochs=1000, patience=50, hidden_dim=64, lr=1e-3), but loads directly from
the real label CSVs instead of the 54/36-trace synthetic split (train.py's
hardcoded trace-count check makes it unusable as-is for this).

--feature-set first_sighting (Finding 36/37 fix attempt): adds
is_first_sighting (derived from historical_frequency==0, no label
regeneration needed) to separate "never seen before" from "seen long
ago" -- time_since_last_access's shared sentinel value for both was
Finding 36's confirmed cause of the GBDT's cluster10 byte-benefit AUC
collapsing to 0.126. Testing whether the same confound affects the MLP
too (Finding 36 flagged this as plausible but unconfirmed). Writes to a
separate checkpoint so the baseline MLP (Finding 24) stays intact.

--train-cluster picks which cluster's labels to train on (default
cluster3, unchanged default behavior -- writes to
models/mlp_real_multioutput_v1.pt exactly as before, the frozen theta_0
several other scripts, e.g. blend_weights_mlp.py, load by that exact
path). Every OTHER known cluster becomes a held-out check automatically.
A non-default --train-cluster writes to a SEPARATE checkpoint
(models/mlp_real_multioutput_<cluster>_v1.pt) so it can never collide
with or overwrite theta_0.

Run from the repository root:
    PYTHONPATH=src python scripts/train_real.py
    PYTHONPATH=src python scripts/train_real.py --feature-set first_sighting
    PYTHONPATH=src python scripts/train_real.py --train-cluster cluster49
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

SEED = 42
# Single source of truth for every cluster's labels this script knows about.
# --train-cluster picks one of these as the training set; every other entry
# becomes an automatic held-out check (see main()). cluster10's labels being
# a _budget-suffixed file is a naming artifact of when it was generated, not
# a different schema -- see Finding 49/50.
ALL_CLUSTER_LABELS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
    "cluster49": Path("results/real_trace/cluster49_horizon500.csv"),
    "cluster50": Path("results/real_trace/cluster50_horizon500.csv"),
    "cluster53": Path("results/real_trace/cluster53_horizon500.csv"),
}
# Historical note (default --train-cluster cluster3 case): cluster45 sits
# intermediate between cluster3 and cluster10 on both churn and object-size
# diversity (docs/decision_log.md), so comparing its transfer behavior
# against cluster10's tests whether byte-benefit transfer failure
# (Finding 9) scales with size-distance from cluster3.
#
# cluster10 used to double as the early-stopping validation set, which meant
# its "transfer" numbers reflected a model-selection decision made using
# cluster10 data, not a genuinely unseen cluster (decision_log.md Finding
# 22, item 2). Early stopping now uses a held-out slice of the training
# cluster's own data instead, so every check cluster stays clean.
VAL_FRACTION = 0.15

TARGET_NAMES = ["net_hit_benefit", "net_byte_hit_benefit"]
# cache_capacity is constant within any single trace run (12673 for cluster3,
# 55068 for cluster10), so it carries no information at training time and
# produces a catastrophic out-of-distribution value when the network built
# for one constant is evaluated against a completely different constant.
# Excluded here; this is specific to comparing exactly two single-capacity
# real clusters, not an issue for the synthetic pipeline (which pools
# traces across three capacities, giving this feature real variance there).
METADATA = {"trace_position", "object_id", "cache_capacity", *TARGET_NAMES}

HIDDEN_DIM = 64
EPOCHS = 1000
PATIENCE = 50
LR = 1e-3
MIN_DELTA = 1e-5


def completeness_label(df, cluster_name, target_window=500_000, horizon=500):
    """Describe whether a cluster's label CSV covers its full intended
    window, determined from the data itself (max trace_position) rather
    than a hardcoded claim that can go stale once a partial run finishes."""
    max_labelable_position = target_window - horizon - 1
    last_position = int(df["trace_position"].max())
    if last_position >= max_labelable_position:
        return f"{cluster_name} (complete, {target_window:,}-request window)"
    return (
        f"{cluster_name} (PARTIAL, {last_position + 1:,}/"
        f"{target_window:,}-request window -- illustrative only)"
    )


def build_model(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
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
        for label, output in (("Constant", constant), ("MLP", prediction)):
            error = output[:, idx] - actual[:, idx]
            mae = np.mean(np.abs(error))
            rmse = np.sqrt(np.mean(error ** 2))
            print(f"    {label:10s} MAE={mae:.4f}  RMSE={rmse:.4f}")
            if label == "MLP":
                rmses.append(float(rmse))
    return rmses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-set", choices=["baseline", "first_sighting"], default="baseline",
    )
    parser.add_argument(
        "--train-cluster", choices=list(ALL_CLUSTER_LABELS), default="cluster3",
        help=(
            "Which cluster's labels to train on. Every other cluster in "
            "ALL_CLUSTER_LABELS becomes an automatic held-out check. "
            "Default (cluster3) reproduces the original proof-of-concept "
            "exactly, including its checkpoint path."
        ),
    )
    args = parser.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_cluster = args.train_cluster
    train_csv = ALL_CLUSTER_LABELS[train_cluster]
    check_csvs = {
        name: path for name, path in ALL_CLUSTER_LABELS.items() if name != train_cluster
    }

    full_train_df = pd.read_csv(train_csv)
    extra_check_dfs = {name: pd.read_csv(path) for name, path in check_csvs.items()}

    # Non-default training clusters always get a cluster-qualified checkpoint
    # path -- never the bare mlp_real_multioutput_v1.pt / _firstsighting_v1.pt
    # names, which several other scripts (blend_weights_mlp.py,
    # evaluate_real_policies.py's default --checkpoint) load as theta_0.
    cluster_suffix = "" if train_cluster == "cluster3" else f"_{train_cluster}"
    if args.feature_set == "first_sighting":
        full_train_df = with_derived_features(full_train_df)
        extra_check_dfs = {name: with_derived_features(df) for name, df in extra_check_dfs.items()}
        output_path = Path(f"models/mlp_real_multioutput{cluster_suffix}_firstsighting_v1.pt")
        expected_n_features = 10
    else:
        output_path = Path(f"models/mlp_real_multioutput{cluster_suffix}_v1.pt")
        expected_n_features = 9

    feature_names = [c for c in full_train_df.columns if c not in METADATA]
    if len(feature_names) != expected_n_features:
        raise ValueError(
            f"Expected {expected_n_features} features (cache_capacity excluded); got {feature_names}"
        )
    for name, df in extra_check_dfs.items():
        if set(df.columns) != set(full_train_df.columns):
            raise ValueError(f"Train and {name} columns differ")

    # Held-out validation split carved out of the training cluster's own
    # rows (shuffled, fixed seed) -- NOT any check cluster -- so every check
    # cluster stays genuinely unseen. See the ALL_CLUSTER_LABELS comment
    # above for why this changed.
    shuffled_idx = np.random.RandomState(SEED).permutation(len(full_train_df))
    n_val = int(round(len(full_train_df) * VAL_FRACTION))
    val_idx, train_idx = shuffled_idx[:n_val], shuffled_idx[n_val:]
    train_df = full_train_df.iloc[train_idx].reset_index(drop=True)
    val_df = full_train_df.iloc[val_idx].reset_index(drop=True)

    X_train = train_df[feature_names].to_numpy(dtype=np.float32)
    X_val = val_df[feature_names].to_numpy(dtype=np.float32)
    y_train = train_df[TARGET_NAMES].to_numpy(dtype=np.float32)
    y_val = val_df[TARGET_NAMES].to_numpy(dtype=np.float32)

    if not all(np.isfinite(a).all() for a in (X_train, X_val, y_train, y_val)):
        raise ValueError("Nonfinite values in features or labels")

    # completeness_label() describes coverage of a cluster's full window; it
    # is not meaningful on a random row-subsample of that window (the max
    # trace_position lands in whichever split happened to draw the last row),
    # so report the training cluster's overall completeness once, not per
    # split.
    train_completeness = completeness_label(full_train_df, train_cluster)
    train_label = f"{train_cluster} train split, {1 - VAL_FRACTION:.0%}"
    val_label = f"{train_cluster} val split, {VAL_FRACTION:.0%} held out"
    print(f"Source: {train_completeness}")
    print(f"Train ({train_label}): {len(X_train):,} samples")
    print(f"Validation ({val_label}): {len(X_val):,} samples")
    for name, df in extra_check_dfs.items():
        extra_label = completeness_label(df, name)
        print(f"Held-out check ({extra_label}): {len(df):,} samples")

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

    model = build_model(len(feature_names), HIDDEN_DIM, len(TARGET_NAMES))
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {parameter_count}")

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
        TARGET_NAMES, target_mean, target_std,
    )
    report_metrics(
        f"Validation ({val_label})",
        model, X_val_t, y_val_t, TARGET_NAMES, target_mean, target_std,
    )
    for name, df in extra_check_dfs.items():
        X_extra = df[feature_names].to_numpy(dtype=np.float32)
        y_extra = df[TARGET_NAMES].to_numpy(dtype=np.float32)
        X_extra_t = torch.from_numpy((X_extra - feature_mean) / feature_std)
        y_extra_t = torch.from_numpy((y_extra - target_mean) / target_std)
        report_metrics(
            f"Held-out check ({completeness_label(df, name)})",
            model, X_extra_t, y_extra_t, TARGET_NAMES, target_mean, target_std,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            },
            "feature_names": feature_names,
            "target_names": TARGET_NAMES,
            "mean": torch.from_numpy(feature_mean),
            "std": torch.from_numpy(feature_std),
            "target_mean": torch.from_numpy(target_mean),
            "target_std": torch.from_numpy(target_std),
            "input_dim": len(feature_names),
            "hidden_dim": HIDDEN_DIM,
            "output_dim": len(TARGET_NAMES),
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
        "generalization claim."
    )


if __name__ == "__main__":
    main()
