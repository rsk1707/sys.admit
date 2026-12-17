#!/usr/bin/env python3
"""Within-cluster feature-to-consequence correlation diagnostic.

Checks whether a learnable relationship between workload features and the
counterfactual labels (net_hit_benefit, net_byte_hit_benefit) exists
WITHIN each cluster's own data, independent of the trained model. This is
aimed squarely at disambiguating Finding 15's cluster10/cluster45
byte-benefit AUC failure (AUC below 0.5 -- backwards ranking) between two
different explanations:

  (a) the model (trained only on cluster3) learned a size/frequency-to-
      byte-benefit relationship specific to cluster3's size distribution,
      which doesn't hold on a cluster with a different size distribution
  (b) there is no learnable relationship between these features and
      byte-benefit on the target cluster at all, so no model could do
      better there

If a feature (e.g. object_size) correlates with net_byte_hit_benefit
within cluster10/cluster45's own data, that favors (a) -- the information
is there, the cluster3-trained model just isn't using it correctly. If
correlations are uniformly weak everywhere, that favors (b).

No model involved -- pure per-cluster Pearson correlation between each of
the 9 input features train_real.py uses (cache_capacity excluded, see
Finding 9) and each of the two targets.

Run from the repository root:
    PYTHONPATH=src python scripts/analyze_feature_correlations.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_CSVS = {
    "cluster3": Path("results/real_trace/cluster3_horizon500.csv"),
    "cluster10": Path("results/real_trace/cluster10_horizon500_budget.csv"),
    "cluster45": Path("results/real_trace/cluster45_horizon500.csv"),
    "cluster49": Path("results/real_trace/cluster49_horizon500.csv"),
    "cluster50": Path("results/real_trace/cluster50_horizon500.csv"),
    "cluster53": Path("results/real_trace/cluster53_horizon500.csv"),
}
OUT_PATH = Path("results/real_trace/real_feature_correlations.csv")

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]
FEATURES = [
    "object_size", "recent_frequency", "historical_frequency",
    "time_since_last_access", "mean_interarrival", "decayed_frequency",
    "cache_occupancy_ratio", "eviction_victim_bytes", "eviction_victim_frequency",
]


def main():
    records = []
    for cluster_name, path in LABEL_CSVS.items():
        df = pd.read_csv(path)
        for feature in FEATURES:
            x = df[feature].to_numpy(dtype=float)
            for target in TARGETS:
                y = df[target].to_numpy(dtype=float)
                corr = (
                    float(np.corrcoef(x, y)[0, 1])
                    if np.std(x) > 0 and np.std(y) > 0 else float("nan")
                )
                records.append(dict(
                    cluster=cluster_name, feature=feature, target=target, correlation=corr,
                ))

    out = pd.DataFrame(records)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    for cluster_name in LABEL_CSVS:
        print(f"\n=== {cluster_name} ===")
        pivot = (
            out[out["cluster"] == cluster_name]
            .pivot(index="feature", columns="target", values="correlation")
        )
        print(pivot.round(4).to_string())

    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
