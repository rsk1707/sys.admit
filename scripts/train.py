
"""Train an admission consequence predictor with configurable outputs.

Run from the repository root:

    PYTHONPATH=src python scripts/train.py --targets all --device cpu
    PYTHONPATH=src python scripts/train.py --targets hits --device cpu
    PYTHONPATH=src python scripts/train.py --targets bytes --device cpu
    PYTHONPATH=src python scripts/train.py --targets hits,bytes --device cuda

Each invocation trains exactly ONE model.

Training and validation use independent traces from generate_experiments.py.
The test split remains untouched until the evaluation protocol is frozen.
"""

import argparse
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


SEED = 42
ROOT = Path("dataset/experiments")

AVAILABLE_TARGETS = {
    "hits": "net_hit_benefit",
    "bytes": "net_byte_hit_benefit",
}

METADATA = {
    "trace_position",
    "object_id",
    *AVAILABLE_TARGETS.values(),
}


def resolve_targets(selection: str) -> tuple[list[str], str]:
    """Resolve requested outputs and determine the checkpoint name."""

    selection = selection.strip().lower()

    if selection == "all":
        selected = list(AVAILABLE_TARGETS)
    else:
        selected = [part.strip() for part in selection.split(",")]

    if not selected or any(
        target not in AVAILABLE_TARGETS for target in selected
    ):
        raise ValueError(
            "Invalid targets. Choose hits, bytes, hits,bytes, or all."
        )

    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate targets are not allowed")

    target_names = [AVAILABLE_TARGETS[name] for name in selected]

    if len(selected) == len(AVAILABLE_TARGETS):
        checkpoint_name = "mlp_multioutput_v1.pt"
    else:
        checkpoint_name = f"mlp_{selected[0]}_v1.pt"

    return target_names, checkpoint_name


def resolve_device(selection: str) -> torch.device:
    """Select CPU or GPU, explicitly rejecting unavailable CUDA."""

    if selection == "auto":
        selection = "cuda" if torch.cuda.is_available() else "cpu"

    if selection == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available")

    return torch.device(selection)


def load_split(root: Path, split: str) -> tuple[pd.DataFrame, int]:
    """Load every CSV belonging to one experiment split."""

    paths = sorted((root / split).glob("*.csv"))

    if not paths:
        raise FileNotFoundError(f"No CSV datasets in {root / split}")

    frames = []

    for path in paths:
        frame = pd.read_csv(path)

        if frame.empty:
            raise ValueError(f"Empty dataset: {path}")

        frames.append(frame)

    return pd.concat(frames, ignore_index=True), len(paths)


def build_model(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
) -> nn.Module:
    """Build a shared-hidden-layer MLP with configurable outputs."""

    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


def report_metrics(
    split_name: str,
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    target_names: list[str],
    target_mean: np.ndarray,
    target_std: np.ndarray,
) -> list[float]:
    """Report prediction quality in original target units."""

    model.eval()

    with torch.no_grad():
        prediction = model(X).detach().cpu().numpy()

    actual = y.detach().cpu().numpy()

    # Reverse training-target normalization.
    prediction = prediction * target_std + target_mean
    actual = actual * target_std + target_mean

    constant = np.broadcast_to(target_mean, actual.shape)

    print(f"\n{split_name} metrics (original label units):")

    model_rmse = []

    for target_idx, target_name in enumerate(target_names):
        print(f"  {target_name}:")

        for label, output in (
            ("Constant", constant),
            ("MLP", prediction),
        ):
            error = output[:, target_idx] - actual[:, target_idx]

            mae = np.mean(np.abs(error))
            rmse = np.sqrt(np.mean(error ** 2))

            print(
                f"    {label:10s} "
                f"MAE={mae:.4f}  RMSE={rmse:.4f}"
            )

            if label == "MLP":
                model_rmse.append(float(rmse))

    return model_rmse


def main():
    parser = argparse.ArgumentParser(
        description="Train a configurable cache admission consequence MLP."
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="auto",
        help="Training device",
    )

    parser.add_argument(
        "--targets",
        type=str,
        default="all",
        help="Output targets: hits, bytes, hits,bytes, or all",
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=400,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=35,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    args = parser.parse_args()

    if args.hidden_dim <= 0 or args.epochs <= 0 or args.patience <= 0:
        parser.error("Hidden dimension, epochs, and patience must be positive")

    if args.lr <= 0:
        parser.error("Learning rate must be positive")

    # -------------------------------------------------------
    # Reproducibility and configuration
    # -------------------------------------------------------

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.set_num_threads(2)

    device = resolve_device(args.device)
    target_names, checkpoint_name = resolve_targets(args.targets)
    output_path = Path("models") / checkpoint_name

    print(f"Training device: {device}")
    print(f"Selected targets: {target_names}")
    print(f"Checkpoint: {output_path}")

    # -------------------------------------------------------
    # Load training and validation datasets
    # -------------------------------------------------------

    train_df, n_train_traces = load_split(ROOT, "train")
    val_df, n_val_traces = load_split(ROOT, "val")

    if n_train_traces != 54 or n_val_traces != 36:
        raise ValueError(
            f"Expected 54 train/36 validation traces; "
            f"got {n_train_traces}/{n_val_traces}"
        )

    if set(train_df.columns) != set(val_df.columns):
        raise ValueError("Train and validation columns differ")

    # Exclude ALL possible labels, even when training only one.
    # Otherwise the unselected label would leak into the features.
    feature_names = [
        col for col in train_df.columns
        if col not in METADATA
    ]

    if len(feature_names) != 10:
        raise ValueError(
            f"Expected 10 features; got {feature_names}"
        )

    X_train = train_df[feature_names].to_numpy(dtype=np.float32)
    X_val = val_df[feature_names].to_numpy(dtype=np.float32)

    y_train = train_df[target_names].to_numpy(dtype=np.float32)
    y_val = val_df[target_names].to_numpy(dtype=np.float32)

    if not all(
        np.isfinite(array).all()
        for array in (X_train, X_val, y_train, y_val)
    ):
        raise ValueError("Nonfinite values in features or labels")

    print(
        f"Train: {len(X_train):,} samples "
        f"({n_train_traces} traces)"
    )

    print(
        f"Validation: {len(X_val):,} samples "
        f"({n_val_traces} traces)"
    )

    print("Test: held out; not loaded")

    # -------------------------------------------------------
    # Normalize using TRAINING statistics only
    # -------------------------------------------------------

    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0

    target_mean = y_train.mean(axis=0)
    target_std = y_train.std(axis=0)
    target_std[target_std < 1e-6] = 1.0

    X_train = torch.from_numpy(
        (X_train - feature_mean) / feature_std
    ).to(device)

    X_val = torch.from_numpy(
        (X_val - feature_mean) / feature_std
    ).to(device)

    y_train = torch.from_numpy(
        (y_train - target_mean) / target_std
    ).to(device)

    y_val = torch.from_numpy(
        (y_val - target_mean) / target_std
    ).to(device)

    # -------------------------------------------------------
    # Build model
    # -------------------------------------------------------

    model = build_model(
        input_dim=X_train.shape[1],
        hidden_dim=args.hidden_dim,
        output_dim=len(target_names),
    ).to(device)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(f"Model parameters: {parameter_count}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    loss_fn = nn.MSELoss()

    # -------------------------------------------------------
    # Train with validation-based early stopping
    # -------------------------------------------------------

    min_delta = 1e-5

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0

    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        prediction = model(X_train)
        loss = loss_fn(prediction, y_train)

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"train normalized MSE={loss.item():.5f} | "
                f"val normalized MSE={val_loss:.5f}",
                flush=True,
            )

        if wait >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    training_seconds = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("No model checkpoint selected")

    model.load_state_dict(best_state)
    model.eval()

    print(
        f"\nBest epoch: {best_epoch} | "
        f"Best val normalized MSE: {best_val_loss:.6f}"
    )

    print(f"Training time: {training_seconds:.2f} seconds")

    # -------------------------------------------------------
    # Report train/validation metrics
    # -------------------------------------------------------

    report_metrics(
        "Training",
        model,
        X_train,
        y_train,
        target_names,
        target_mean,
        target_std,
    )

    validation_rmse = report_metrics(
        "Validation",
        model,
        X_val,
        y_val,
        target_names,
        target_mean,
        target_std,
    )

    # -------------------------------------------------------
    # Save a portable checkpoint
    # -------------------------------------------------------

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    torch.save(
        {
            "model_state_dict": cpu_state,
            "feature_names": feature_names,
            "target_names": target_names,
            "mean": torch.from_numpy(feature_mean),
            "std": torch.from_numpy(feature_std),
            "target_mean": torch.from_numpy(target_mean),
            "target_std": torch.from_numpy(target_std),
            "input_dim": len(feature_names),
            "hidden_dim": args.hidden_dim,
            "output_dim": len(target_names),
            "horizon": 100,
            "continuation": "FrequencyThreshold(3)",
            "best_epoch": best_epoch,
            "val_normalized_mse": best_val_loss,
            "validation_rmse": validation_rmse,
            "train_traces": n_train_traces,
            "val_traces": n_val_traces,
            "seed": SEED,
            "training_seconds": training_seconds,
            "parameter_count": parameter_count,
            "learning_rate": args.lr,
            "max_epochs": args.epochs,
            "patience": args.patience,
        },
        output_path,
    )

    print(f"\nModel saved to {output_path}")
    print("Test data remain untouched.")


if __name__ == "__main__":
    main()
