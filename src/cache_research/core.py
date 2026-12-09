"""Small deterministic byte-capacity LRU cache and counterfactual replay."""
from __future__ import annotations
from collections import OrderedDict, deque, Counter
from dataclasses import dataclass, asdict
from typing import Callable, Iterable
import copy


class FrequencyThreshold:
    def __init__(self, threshold: int, history=()):
        if threshold < 1:
            raise ValueError("Threshold must be positive")

        self.threshold = threshold
        self.counts = Counter(req.key for req in history)

    def __call__(self, cache, request):
        return self.counts[request.key] >= self.threshold

    def clone(self):
        new = FrequencyThreshold.__new__(FrequencyThreshold)
        new.threshold = self.threshold
        new.counts = self.counts.copy()  # shallow copy: int values are immutable
        return new

    def observe(self, request: Request) -> None:
        self.counts[request.key] += 1


@dataclass(frozen=True)
class Request:
    key: str
    size: int


@dataclass(frozen=True)
class AdmissionFeatures:
    object_size: int
    recent_frequency: int
    historical_frequency: int
    time_since_last_access: int
    mean_interarrival: float
    decayed_frequency: float
    cache_occupancy_ratio: float
    eviction_victim_bytes: int
    eviction_victim_frequency: int
    cache_capacity: int

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


class FeatureTracker:
    """O(1)-amortized per-request feature state (Checkpoint 2 feedback).

    Maintains per-object counts / first-last access / lazy exponential decay
    and a fixed recent window, so feature extraction no longer rescans the
    full request history. Features match ``extract_features`` exactly for the
    same observed prefix (see tests).
    """

    def __init__(self, *, recent_window: int = 32, decay: float = 0.9):
        if recent_window <= 0 or not 0 < decay < 1:
            raise ValueError("Invalid feature parameters")
        self.recent_window = recent_window
        self.decay = decay
        self.length = 0
        self.counts: dict[str, int] = {}
        self.first_index: dict[str, int] = {}
        self.last_index: dict[str, int] = {}
        # Lazy decayed frequency: value is exact at ``decayed_at[key]`` history length.
        self.decayed_value: dict[str, float] = {}
        self.decayed_at: dict[str, int] = {}
        self.recent: deque[str] = deque(maxlen=recent_window)

    def observe(self, request: Request) -> None:
        key = request.key
        new_length = self.length + 1
        old = self.decayed_value.get(key, 0.0)
        old_at = self.decayed_at.get(key, 0)
        # Bring stored decayed mass forward to the previous length, then add
        # the current occurrence at the new length: D' = decay * D_at_len + 1.
        brought = old * (self.decay ** (self.length - old_at)) if self.length else 0.0
        # Stored value is exact at length `new_length` (= self.length + 1), so
        # this occurrence's own contribution is decay**(new_length - length) =
        # decay**1 = decay, not 1.0 -- matches extract_features' convention of
        # summing decay**(len(history) - position) over all occurrences.
        self.decayed_value[key] = self.decay * brought + self.decay
        self.decayed_at[key] = new_length

        if key in self.counts:
            self.counts[key] += 1
        else:
            self.counts[key] = 1
            self.first_index[key] = self.length
        self.last_index[key] = self.length
        self.recent.append(key)
        self.length = new_length

    def clone(self) -> FeatureTracker:
        new = FeatureTracker(recent_window=self.recent_window, decay=self.decay)
        new.length = self.length
        new.counts = dict(self.counts)
        new.first_index = dict(self.first_index)
        new.last_index = dict(self.last_index)
        new.decayed_value = dict(self.decayed_value)
        new.decayed_at = dict(self.decayed_at)
        new.recent = deque(self.recent, maxlen=self.recent_window)
        return new

    def _decayed_at_length(self, key: str, length: int) -> float:
        if key not in self.decayed_value:
            return 0.0
        return self.decayed_value[key] * (
            self.decay ** (length - self.decayed_at[key])
        )

    def features(self, cache: LRUCache, incoming: Request) -> AdmissionFeatures:
        if incoming.size <= 0:
            raise ValueError("Object size must be positive")

        n = self.length
        count = self.counts.get(incoming.key, 0)
        if count:
            gap = n - self.last_index[incoming.key]
            first = self.first_index[incoming.key]
            last = self.last_index[incoming.key]
            mean_gap = (last - first) / (count - 1) if count > 1 else float(n + 1)
        else:
            gap = n + 1
            mean_gap = float(n + 1)

        decayed = self._decayed_at_length(incoming.key, n)
        recent_frequency = sum(1 for key in self.recent if key == incoming.key)

        deficit = max(0, cache.used_bytes + incoming.size - cache.capacity)
        victim_bytes = 0
        victim_frequency = 0
        for key, size in cache.items.items():
            if victim_bytes >= deficit:
                break
            victim_bytes += size
            victim_frequency += self.counts.get(key, 0)

        return AdmissionFeatures(
            object_size=incoming.size,
            recent_frequency=recent_frequency,
            historical_frequency=count,
            time_since_last_access=gap,
            mean_interarrival=mean_gap,
            decayed_frequency=decayed,
            cache_occupancy_ratio=cache.used_bytes / cache.capacity,
            eviction_victim_bytes=victim_bytes,
            eviction_victim_frequency=victim_frequency,
            cache_capacity=cache.capacity,
        )


def extract_features(
    cache: LRUCache,
    incoming: Request,
    history: Iterable[Request] = (),
    *,
    recent_window: int = 32,
    decay: float = 0.9,
    tracker: FeatureTracker | None = None,
) -> AdmissionFeatures:
    """Extract admission features.

    Prefer ``tracker`` (O(1)) when available. The history-scan path is kept
    for equivalence tests and older call sites.
    """
    if tracker is not None:
        return tracker.features(cache, incoming)

    if recent_window <= 0 or not 0 < decay < 1:
        raise ValueError("Invalid feature parameters")

    if incoming.size <= 0:
        raise ValueError("Object size must be positive")

    history = tuple(history)

    positions = [
        i for i, request in enumerate(history)
        if request.key == incoming.key
    ]

    count = len(positions)

    gap = (
        len(history) - positions[-1]
        if count else len(history) + 1
    )

    mean_gap = (
        (positions[-1] - positions[0]) / (count - 1)
        if count > 1 else float(len(history) + 1)
    )

    decayed = sum(
        decay ** (len(history) - i)
        for i in positions
    )

    frequencies = {}

    for request in history:
        frequencies[request.key] = (
            frequencies.get(request.key, 0) + 1
        )

    deficit = max(
        0,
        cache.used_bytes + incoming.size - cache.capacity
    )

    victim_bytes = 0
    victim_frequency = 0

    for key, size in cache.items.items():
        if victim_bytes >= deficit:
            break

        victim_bytes += size
        victim_frequency += frequencies.get(key, 0)

    return AdmissionFeatures(
        object_size=incoming.size,
        recent_frequency=sum(
            request.key == incoming.key
            for request in history[-recent_window:]
        ),
        historical_frequency=count,
        time_since_last_access=gap,
        mean_interarrival=mean_gap,
        decayed_frequency=decayed,
        cache_occupancy_ratio=cache.used_bytes / cache.capacity,
        eviction_victim_bytes=victim_bytes,
        eviction_victim_frequency=victim_frequency,
        cache_capacity=cache.capacity,
    )

@dataclass
class Metrics:
    requests: int = 0
    hits: int = 0
    requested_bytes: int = 0
    hit_bytes: int = 0
    admitted_bytes: int = 0
    evicted_bytes: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    @property
    def byte_hit_rate(self) -> float:
        return self.hit_bytes / self.requested_bytes if self.requested_bytes else 0.0

class LRUCache:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.items: OrderedDict[str, int] = OrderedDict()
        self.used_bytes = 0

    def clone(self) -> LRUCache:
        new = LRUCache.__new__(LRUCache)
        new.capacity = self.capacity
        new.items = OrderedDict(self.items)  # shallow copy: str keys, int values both immutable
        new.used_bytes = self.used_bytes
        return new

    def contains(self, key: str) -> bool:
        return key in self.items

    def hit(self, key: str) -> None:
        self.items.move_to_end(key)

    def admit(self, request: Request) -> tuple[bool, int]:
        if request.size <= 0:
            raise ValueError("object size must be positive")
        if request.size > self.capacity:
            return False, 0
        if request.key in self.items:
            self.used_bytes -= self.items.pop(request.key)
        evicted = 0
        while self.used_bytes + request.size > self.capacity:
            _, size = self.items.popitem(last=False)
            self.used_bytes -= size
            evicted += size
        self.items[request.key] = request.size
        self.used_bytes += request.size
        return True, evicted

# Policy called only on misses, and can inspect cache state and request.
AdmissionPolicy = Callable[[LRUCache, Request], bool]

def always_admit(cache: LRUCache, request: Request) -> bool:
    return request.size <= cache.capacity

def size_threshold(max_size: int) -> AdmissionPolicy:
    return lambda cache, request: request.size <= max_size


def step(cache: LRUCache, request: Request, metrics: Metrics,
         policy: AdmissionPolicy = always_admit, force_admission: bool | None = None) -> None:
    if request.size <= 0:
        raise ValueError("object size must be positive")
    metrics.requests += 1
    metrics.requested_bytes += request.size
    if callable(getattr(policy, "observe", None)):
        policy.observe(request)
    if cache.contains(request.key):
        # A hit updates recency. The model assumes object size is stable.
        if cache.items[request.key] != request.size:
            raise ValueError("size changed for cached object")
        metrics.hits += 1
        metrics.hit_bytes += request.size
        cache.hit(request.key)
        return
    should_admit = policy(cache, request) if force_admission is None else force_admission
    if should_admit:
        admitted, evicted = cache.admit(request)
        if admitted:
            metrics.admitted_bytes += request.size
            metrics.evicted_bytes += evicted

def replay(cache: LRUCache, requests: Iterable[Request],
           policy: AdmissionPolicy = always_admit) -> Metrics:
    metrics = Metrics()
    for request in requests:
        step(cache, request, metrics, policy)
    return metrics

@dataclass(frozen=True)
class Counterfactual:
    features: AdmissionFeatures
    admit_hits: int
    reject_hits: int
    net_hit_benefit: int
    admit_hit_bytes: int
    reject_hit_bytes: int
    net_byte_hit_benefit: int
    admit_bytes: int
    reject_bytes: int


def counterfactual(
    cache: LRUCache,
    incoming: Request,
    future: Iterable[Request],
    continuation: AdmissionPolicy = always_admit,
    *,
    history: Iterable[Request] = (),
    recent_window: int = 32,
    decay: float = 0.9,
    tracker: FeatureTracker | None = None,
) -> Counterfactual:
    
    if cache.contains(incoming.key):
        raise ValueError("counterfactual requires an incoming cache miss")
    if incoming.size > cache.capacity:
        raise ValueError("incoming object cannot fit in cache")

    features = extract_features(
        cache,
        incoming,
        history,
        recent_window=recent_window,
        decay=decay,
        tracker=tracker,
    )

    future = tuple(future)

    admit_cache = cache.clone()
    reject_cache = cache.clone()

    # Independent policy states
    admit_policy = copy.deepcopy(continuation)
    reject_policy = copy.deepcopy(continuation)

    admit_m, reject_m = Metrics(), Metrics()

    # Force the initial admission decisions
    step(admit_cache, incoming, admit_m, admit_policy, force_admission=True)
    step(reject_cache, incoming, reject_m, reject_policy, force_admission=False)

    # Replay future requests independently
    future_admit = replay(admit_cache, future, admit_policy)
    future_reject = replay(reject_cache, future, reject_policy)

    
    return Counterfactual(
        features=features,

        admit_hits=future_admit.hits,
        reject_hits=future_reject.hits,
        net_hit_benefit=(
            future_admit.hits - future_reject.hits
        ),

        admit_hit_bytes=future_admit.hit_bytes,
        reject_hit_bytes=future_reject.hit_bytes,
        net_byte_hit_benefit=(
            future_admit.hit_bytes - future_reject.hit_bytes
        ),

        admit_bytes=admit_m.admitted_bytes + future_admit.admitted_bytes,
        reject_bytes=reject_m.admitted_bytes + future_reject.admitted_bytes,
    )

