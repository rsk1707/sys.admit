import random
from cache_research.core import Request


def generate_zipf_trace(
    n_requests: int = 10000,
    n_objects: int = 1000,
    zipf_alpha: float = 1.2,
    min_size: int = 1,
    max_size: int = 100,
    seed: int = 49,
    size_dist: str = "uniform"
) -> list[Request]:
    """
    Generate a synthetic cache workload.

    Object popularity follows a Zipf distribution:
        P(object_i) proportional to 1 / rank_i^alpha

    Each object has a fixed size across requests.
    """

    if n_requests < 0 or n_objects <= 0:
        raise ValueError("Invalid request or object count")

    if zipf_alpha <= 0:
        raise ValueError("zipf_alpha must be positive")

    if min_size <= 0 or max_size < min_size:
        raise ValueError("Invalid object size range")

    rng = random.Random(seed)
    object_ids = list(range(n_objects))
    object_sizes = { obj_id: (
        rng.randint(min_size, max_size)
        if size_dist == "uniform"
        else max(
            min_size,
            min(max_size, round(rng.lognormvariate(3, 1)))
        )) for obj_id in object_ids}
    # Higher-ranked objects are more popular.
    weights = [ 1.0 / (rank ** zipf_alpha) for rank in range(1, n_objects + 1)]

    sampled_ids = rng.choices(
        object_ids,
        weights=weights,
        k=n_requests,
    )

    return [
        Request(
            key=str(obj_id),
            size=object_sizes[obj_id],
        )
        for obj_id in sampled_ids
    ]
