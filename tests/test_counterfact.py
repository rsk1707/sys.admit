from cache_research.core import LRUCache, Request, counterfactual, FrequencyThreshold

cache = LRUCache(100)
incoming = Request("A", 10)
future = [Request("A", 10)] * 20

policy = FrequencyThreshold(threshold=3)

cf = counterfactual(cache, incoming, future, continuation=policy)

print("Admit hits:", cf.admit_hits)
print("Reject hits:", cf.reject_hits)
print("Net benefit:", cf.net_hit_benefit)