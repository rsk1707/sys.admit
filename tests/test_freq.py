
from copy import deepcopy
from cache_research.core import LRUCache, Request, FrequencyThreshold, Metrics, step

cache = LRUCache(100)
policy = FrequencyThreshold(3)
metrics = Metrics()

# Test 1: Frequency updates on both misses and hits
for i in range(5):
    step(cache, Request("A", 10), metrics, policy)
    print(f"Request {i+1}: count={policy.counts['A']}, cached={cache.contains('A')}")

assert policy.counts["A"] == 5
assert metrics.hits == 2

# Test 2: Counterfactual policies are independent
branch_a = deepcopy(policy)
branch_b = deepcopy(policy)

branch_a.counts["B"] += 1

assert branch_b.counts["B"] == 0
assert policy.counts["B"] == 0

print("All checks passed!")
