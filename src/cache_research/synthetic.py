"""Synthetic Zipf cache workloads, with optional popularity churn."""
from __future__ import annotations

import random

from cache_research.core import Request


def _object_sizes(rng: random.Random, object_ids, min_size, max_size, size_dist: str):
    sizes = {}
    for obj_id in object_ids:
        if size_dist == "uniform":
            sizes[obj_id] = rng.randint(min_size, max_size)
        elif size_dist == "lognormal":
            sizes[obj_id] = max(
                min_size,
                min(max_size, round(rng.lognormvariate(3, 1))),
            )
        else:
            raise ValueError(f"Unknown size_dist: {size_dist}")
    return sizes


def generate_zipf_trace(
    n_requests: int = 10000,
    n_objects: int = 1000,
    zipf_alpha: float = 1.2,
    min_size: int = 1,
    max_size: int = 100,
    seed: int = 49,
    size_dist: str = "uniform",
    *,
    churn_phases: int = 1,
    one_hit_fraction: float = 0.0,
) -> list[Request]:
    """Generate a synthetic cache workload.

    Object popularity follows a Zipf distribution:
        P(object_i) proportional to 1 / rank_i^alpha

    Each catalog object has a fixed size across requests.

    Checkpoint 1 feedback: fixed Zipf over a static catalog makes admission
    "too easy" (protect the known-popular set). Optional churn:

    - ``churn_phases`` > 1 splits the trace into equal-length phases and
      independently re-ranks Zipf popularity each phase (shifting popularity).
    - ``one_hit_fraction`` in [0, 1) injects unique one-shot object IDs on that
      fraction of requests (one-hit wonders / catalog growth).
    """
    if n_requests < 0 or n_objects <= 0:
        raise ValueError("Invalid request or object count")
    if zipf_alpha <= 0:
        raise ValueError("zipf_alpha must be positive")
    if min_size <= 0 or max_size < min_size:
        raise ValueError("Invalid object size range")
    if churn_phases < 1:
        raise ValueError("churn_phases must be >= 1")
    if not 0.0 <= one_hit_fraction < 1.0:
        raise ValueError("one_hit_fraction must be in [0, 1)")
    if size_dist not in ("uniform", "lognormal"):
        raise ValueError(f"Unknown size_dist: {size_dist}")

    rng = random.Random(seed)
    catalog_ids = list(range(n_objects))
    object_sizes = _object_sizes(rng, catalog_ids, min_size, max_size, size_dist)

    phase_len = n_requests // churn_phases
    # Remainder goes into the last phase so len(trace) == n_requests.
    traces: list[Request] = []
    next_transient_id = n_objects

    for phase in range(churn_phases):
        start = phase * phase_len
        end = n_requests if phase == churn_phases - 1 else (phase + 1) * phase_len
        # Independent Zipf ranking per phase (identity permutation for phase 0
        # keeps backward-compatible traces when churn_phases == 1).
        if churn_phases == 1:
            ranked_ids = catalog_ids
        else:
            ranked_ids = catalog_ids[:]
            rng.shuffle(ranked_ids)
        weights = [1.0 / (rank ** zipf_alpha) for rank in range(1, n_objects + 1)]

        for _ in range(end - start):
            if one_hit_fraction > 0.0 and rng.random() < one_hit_fraction:
                oid = next_transient_id
                next_transient_id += 1
                size = (
                    rng.randint(min_size, max_size)
                    if size_dist == "uniform"
                    else max(min_size, min(max_size, round(rng.lognormvariate(3, 1))))
                )
                object_sizes[oid] = size
            else:
                oid = rng.choices(ranked_ids, weights=weights, k=1)[0]
            traces.append(Request(key=str(oid), size=object_sizes[oid]))

    return traces
