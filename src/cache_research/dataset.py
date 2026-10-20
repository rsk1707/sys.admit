import random
from cache_research.core import (
    LRUCache,
    Request,
    always_admit,
    counterfactual,
    step,
    Metrics,
    FrequencyThreshold,
)



import csv

from cache_research.core import (
    LRUCache,
    Request,
    always_admit,
    counterfactual,
    step,
)


def generate_dataset(
    trace: list[Request],
    cache_capacity: int,
    horizon: int = 100,
    output_path: str = "dataset.csv",
    policy=None,
) -> int:

    if horizon <= 0:
        raise ValueError("horizon must be positive")

    if policy is None:
        policy = FrequencyThreshold(3)
        
    cache = LRUCache(cache_capacity)
    rows = []
    mainMetrics = Metrics()
    for j, request in enumerate(trace):

        has_full_horizon = j + horizon < len(trace)
        # Check Miss
        if has_full_horizon and not cache.contains(request.key):

            future = trace[j + 1:j + 1 + horizon]

            cf = counterfactual(
                cache,
                request,
                future,
                continuation=policy,
                history=trace[:j],
            )

            rows.append({
                "trace_position": j,
                "object_id": request.key,
                **cf.features.as_dict(),
                "net_hit_benefit": cf.net_hit_benefit,
                "net_byte_hit_benefit": cf.net_byte_hit_benefit,
            })

        # Advance cache with admission policy
        step(cache, request, mainMetrics, policy)

    if rows:
        with open(output_path, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=rows[0].keys(),
            )
            writer.writeheader()
            writer.writerows(rows)

    return len(rows)
