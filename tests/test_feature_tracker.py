"""FeatureTracker must match extract_features on the same history prefix."""
import unittest

from cache_research.core import (
    FeatureTracker,
    LRUCache,
    Request,
    extract_features,
    step,
    Metrics,
    always_admit,
)


class FeatureTrackerTests(unittest.TestCase):
    def test_matches_extract_features_on_prefix(self):
        trace = [
            Request("a", 2),
            Request("b", 3),
            Request("a", 2),
            Request("c", 4),
            Request("b", 3),
            Request("a", 2),
            Request("d", 1),
        ]
        cache = LRUCache(10)
        metrics = Metrics()
        tracker = FeatureTracker()

        for i, request in enumerate(trace):
            # Features for a miss use history before the current request.
            if not cache.contains(request.key) and request.size <= cache.capacity:
                slow = extract_features(cache, request, trace[:i])
                fast = tracker.features(cache, request)
                self.assertEqual(slow.as_dict(), fast.as_dict(), msg=f"mismatch at i={i}")
            step(cache, request, metrics, always_admit)
            tracker.observe(request)

    def test_clone_independent(self):
        tracker = FeatureTracker()
        tracker.observe(Request("a", 1))
        cloned = tracker.clone()
        tracker.observe(Request("b", 1))
        self.assertEqual(cloned.length, 1)
        self.assertEqual(tracker.length, 2)
        self.assertNotIn("b", cloned.counts)


if __name__ == "__main__":
    unittest.main()
