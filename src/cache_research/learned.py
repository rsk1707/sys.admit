"""Shared helpers for frozen learned admission policies (real-trace eval)."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cache_research.core import FeatureTracker, LRUCache
from cache_research.features import derive_live_feature


TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]


def load_mlp_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["target_names"] != TARGETS:
        raise ValueError("Expected shared model with hit and byte-hit outputs")
    model = nn.Sequential(
        nn.Linear(checkpoint["input_dim"], checkpoint["hidden_dim"]),
        nn.ReLU(),
        nn.Linear(checkpoint["hidden_dim"], checkpoint["output_dim"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def fit_real_scales(labels_csv: Path) -> dict:
    import pandas as pd

    df = pd.read_csv(labels_csv)
    h = df["net_hit_benefit"].to_numpy(dtype=float)
    b = df["net_byte_hit_benefit"].to_numpy(dtype=float)
    s = df["object_size"].to_numpy(dtype=float)
    return {
        "hits_rms": float(np.sqrt(np.mean(h ** 2))),
        "bytes_rms": float(np.sqrt(np.mean(b ** 2))),
        "write_mean_size": float(s.mean()),
    }


class NumpyMLP:
    """Plain NumPy forward pass for the 1-hidden-layer ReLU MLP.

    Used for deployment-cost measurement so latency is not dominated by
    PyTorch framework overhead on a ~770-parameter model.
    """

    def __init__(self, checkpoint: dict):
        state = checkpoint["model_state_dict"]
        self.w1 = state["0.weight"].detach().cpu().numpy().astype(np.float32)
        self.b1 = state["0.bias"].detach().cpu().numpy().astype(np.float32)
        self.w2 = state["2.weight"].detach().cpu().numpy().astype(np.float32)
        self.b2 = state["2.bias"].detach().cpu().numpy().astype(np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        hidden = np.maximum(0.0, x @ self.w1.T + self.b1)
        return hidden @ self.w2.T + self.b2


def calibrate_utility_threshold(u_pred: np.ndarray, u_true: np.ndarray) -> float:
    """Pick tau so predicted admit rate matches label admit rate (u_true > 0).

    Checkpoint 2 feedback: zero-inflated labels can push predicted ΔH / U
    below 0 for almost every miss; calibrating the threshold keeps
    hits-only from collapsing to "admit nothing."
    """
    u_pred = np.asarray(u_pred, dtype=float)
    u_true = np.asarray(u_true, dtype=float)
    n = len(u_pred)
    if n == 0:
        return 0.0
    target_count = int(round(float(np.mean(u_true > 0)) * n))
    order = np.sort(u_pred)[::-1]
    if target_count <= 0:
        return float(order[0])
    if target_count >= n:
        return float(order[-1] - 1e-12)
    return float(order[target_count - 1] - 1e-12)


def predict_consequences(checkpoint: dict, model, X: np.ndarray, *, use_numpy: bool = False):
    """Return (h_pred, b_pred) arrays in original label units."""
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
    target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)
    X_norm = (np.asarray(X, dtype=np.float32) - mean) / std
    if use_numpy:
        normalized = NumpyMLP(checkpoint)(X_norm)
    else:
        with torch.no_grad():
            normalized = model(torch.from_numpy(X_norm)).numpy()
    predicted = normalized * target_std + target_mean
    return predicted[:, 0], predicted[:, 1]


class LearnedAdmissionPolicy:
    """Frozen MLP admission policy with O(1) FeatureTracker.

    ``step()`` calls ``observe`` before ``__call__`` on misses and only
    ``observe`` on hits. Pending-request buffering keeps features aligned
    with offline labels (history before the current miss).
    """

    def __init__(
        self,
        model,
        checkpoint,
        scales,
        hit_weight,
        byte_weight,
        write_weight,
        *,
        utility_threshold: float = 0.0,
        byte_proxy: bool = False,
        use_numpy: bool = False,
        target_admit_rate: float | None = None,
        recalibrate_every: int = 0,
        recalibrate_window: int = 500,
    ):
        self.torch_model = model
        self.numpy_model = NumpyMLP(checkpoint) if use_numpy else None
        self.use_numpy = use_numpy
        self.feature_names = list(checkpoint["feature_names"])
        self.mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["std"], dtype=np.float32)
        self.target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
        self.target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)
        self.scales = scales
        self.hit_weight = hit_weight
        self.byte_weight = byte_weight
        self.write_weight = write_weight
        self.utility_threshold = utility_threshold
        self.byte_proxy = byte_proxy
        self.tracker = FeatureTracker()
        self._pending = None
        self.decisions = 0
        self.accepted = 0
        self.last_utilities: list[float] = []
        self.last_hit_preds: list[float] = []
        # Adaptive recalibration (decision_log.md Finding 20.4 / 22.1): a
        # threshold calibrated once on an offline aggregate distribution
        # does not track the live replay's own self-selected utility
        # distribution (confirmed: true labels do not drift across the
        # replay, so the once-collapsed accept rate is a live-feature-
        # distribution-shift artifact, not a change in the data). Disabled
        # by default (recalibrate_every=0) so existing callers/numbers are
        # unaffected.
        self.target_admit_rate = target_admit_rate
        self.recalibrate_every = recalibrate_every
        self._recent_utilities: deque[float] = deque(maxlen=recalibrate_window)
        self._decisions_since_recal = 0

    def set_weights(self, hit_weight, byte_weight, write_weight):
        self.hit_weight = hit_weight
        self.byte_weight = byte_weight
        self.write_weight = write_weight
        # The utility distribution under the new weights has nothing to do
        # with the old one -- stale pre-switch utilities would otherwise
        # pollute the next recalibration window.
        self._recent_utilities.clear()
        self._decisions_since_recal = 0

    def _maybe_recalibrate(self, utility: float) -> None:
        if self.recalibrate_every <= 0 or self.target_admit_rate is None:
            return
        self._recent_utilities.append(utility)
        self._decisions_since_recal += 1
        if self._decisions_since_recal < self.recalibrate_every:
            return
        self._decisions_since_recal = 0
        if len(self._recent_utilities) < self.recalibrate_every:
            return
        # Threshold = the quantile of recently-seen utilities that admits
        # target_admit_rate of them -- tracks the live, self-selected
        # distribution instead of a static offline one.
        quantile = 1.0 - self.target_admit_rate
        self.utility_threshold = float(
            np.quantile(np.asarray(self._recent_utilities, dtype=float), quantile)
        )

    def observe(self, request):
        if self._pending is not None:
            self.tracker.observe(self._pending)
            self._pending = None
        self._pending = request

    def _flush_pending(self):
        if self._pending is not None:
            self.tracker.observe(self._pending)
            self._pending = None

    def _predict(self, x_norm: np.ndarray) -> np.ndarray:
        if self.use_numpy:
            out = self.numpy_model(x_norm)
        else:
            with torch.no_grad():
                out = self.torch_model(torch.from_numpy(x_norm)).numpy()
        return out * self.target_std + self.target_mean

    def __call__(self, cache: LRUCache, request) -> bool:
        self.decisions += 1
        feat = self.tracker.features(cache, request).as_dict()
        self._flush_pending()
        feat = derive_live_feature(feat)

        x = np.array([feat[name] for name in self.feature_names], dtype=np.float32)
        predicted = self._predict((x - self.mean) / self.std)
        hit_benefit = float(predicted[0])
        byte_benefit = (
            hit_benefit * float(request.size)
            if self.byte_proxy
            else float(predicted[1])
        )
        utility = (
            self.hit_weight * hit_benefit / self.scales["hits_rms"]
            + self.byte_weight * byte_benefit / self.scales["bytes_rms"]
            - self.write_weight * request.size / self.scales["write_mean_size"]
        )
        self.last_utilities.append(utility)
        self.last_hit_preds.append(hit_benefit)
        decision = bool(
            utility > self.utility_threshold and request.size <= cache.capacity
        )
        self.accepted += decision
        # Recalibrate after deciding, so this step's decision still used the
        # threshold in effect going in -- only future decisions see the update.
        self._maybe_recalibrate(utility)
        return decision
