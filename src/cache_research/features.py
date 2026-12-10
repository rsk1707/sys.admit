"""Derived-feature helpers shared across model architectures.

Finding 36 fix attempt: time_since_last_access's sentinel value
(length+1 for a never-before-seen object) means the same large number as
"seen long ago" on a stable cluster -- those mean opposite things for
future value, and a model trained on a stable cluster learns the stable
cluster's meaning. is_first_sighting makes that distinction an explicit,
separate feature instead of folding it into the recency scale. Derived
from historical_frequency, already present in every existing label CSV
and in FeatureTracker's live output -- no label regeneration, no
core.py/FeatureTracker change needed to test this, for either
architecture.
"""
from __future__ import annotations

DERIVED_FEATURE = "is_first_sighting"


def with_derived_features(df):
    """Add is_first_sighting to a label dataframe. Safe to call
    unconditionally -- harmless extra column if a checkpoint's
    feature_names doesn't include it."""
    df = df.copy()
    df[DERIVED_FEATURE] = (df["historical_frequency"] == 0).astype(float)
    return df


def derive_live_feature(feat: dict) -> dict:
    """Add is_first_sighting to a live FeatureTracker feature dict (same
    derivation as with_derived_features, for the __call__ hot path)."""
    feat[DERIVED_FEATURE] = 1.0 if feat["historical_frequency"] == 0 else 0.0
    return feat
