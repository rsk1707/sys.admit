"""GBDT consequence predictor and admission policy (model-experimentation).

Motivated by decision_log.md Finding 26: the MLP's AUC failure on
cluster10 traced to z-score normalization crushing historical_frequency's
range to a 0.0012-wide sliver. Tree splits operate on raw feature values,
not normalized ones, so they cannot fail via that specific mechanism --
this tests whether that changes anything, not whether GBDTs are "better."

Two independent HistGradientBoostingRegressors (one per target), not a
true shared/joint multi-output model -- sklearn has no mature joint
multi-output boosting equivalent to the MLP's shared hidden layer. This
is a deliberate, disclosed scope limit: it also happens to double as the
"separate objective-specific learned models" baseline CLAUDE.md Section 6
calls for, but it does not test RQ1's "one shared representation" claim
the way the MLP or MMoE does.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from cache_research.core import FeatureTracker, LRUCache
from cache_research.features import DERIVED_FEATURE, derive_live_feature, with_derived_features

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]


def fit_gbdt_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
    max_iter: int = 300,
    early_stopping: bool = True,
    validation_fraction: float = 0.15,
    n_iter_no_change: int = 15,
) -> dict:
    """Fit one GBDT per target. No feature normalization -- raw values."""
    models = {}
    for idx, target in enumerate(TARGETS):
        model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            random_state=seed,
        )
        model.fit(X_train, y_train[:, idx])
        models[target] = model
    return models


def save_gbdt_checkpoint(path: Path, models: dict, feature_names: list[str], **metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": models,
            "feature_names": feature_names,
            "target_names": TARGETS,
            **metadata,
        },
        path,
    )


def load_gbdt_checkpoint(path: Path) -> dict:
    checkpoint = joblib.load(path)
    if checkpoint["target_names"] != TARGETS:
        raise ValueError("Expected GBDT checkpoint with hit and byte-hit targets")
    return checkpoint


def predict_consequences_gbdt(checkpoint: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (h_pred, b_pred), original label units -- no denormalization needed."""
    models = checkpoint["models"]
    h_pred = models["net_hit_benefit"].predict(X)
    b_pred = models["net_byte_hit_benefit"].predict(X)
    return h_pred, b_pred


class GBDTAdmissionPolicy:
    """Frozen GBDT admission policy -- same interface as LearnedAdmissionPolicy
    (cache_research.learned) so it is a drop-in replacement in step()/replay().
    No feature normalization: GBDT splits operate on raw feature values.
    """

    def __init__(
        self,
        checkpoint: dict,
        scales: dict,
        hit_weight: float,
        byte_weight: float,
        write_weight: float,
        *,
        utility_threshold: float = 0.0,
        byte_proxy: bool = False,
    ):
        self.models = checkpoint["models"]
        self.feature_names = list(checkpoint["feature_names"])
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

    def set_weights(self, hit_weight, byte_weight, write_weight):
        self.hit_weight = hit_weight
        self.byte_weight = byte_weight
        self.write_weight = write_weight

    def observe(self, request):
        if self._pending is not None:
            self.tracker.observe(self._pending)
            self._pending = None
        self._pending = request

    def _flush_pending(self):
        if self._pending is not None:
            self.tracker.observe(self._pending)
            self._pending = None

    def __call__(self, cache: LRUCache, request) -> bool:
        self.decisions += 1
        feat = self.tracker.features(cache, request).as_dict()
        self._flush_pending()
        feat = derive_live_feature(feat)

        x = np.array([[feat[name] for name in self.feature_names]], dtype=np.float64)
        hit_benefit = float(self.models["net_hit_benefit"].predict(x)[0])
        byte_benefit = (
            hit_benefit * float(request.size)
            if self.byte_proxy
            else float(self.models["net_byte_hit_benefit"].predict(x)[0])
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
        return decision
