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
    def assert_features_equal(self, slow, fast, msg):
        slow_d, fast_d = slow.as_dict(), fast.as_dict()
        self.assertEqual(slow_d.keys(), fast_d.keys(), msg=msg)
        for key in slow_d:
            if isinstance(slow_d[key], float):
                self.assertAlmostEqual(slow_d[key], fast_d[key], places=9, msg=f"{msg} field={key}")
            else:
                self.assertEqual(slow_d[key], fast_d[key], msg=f"{msg} field={key}")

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
                self.assert_features_equal(slow, fast, msg=f"mismatch at i={i}")
            step(cache, request, metrics, always_admit)
            tracker.observe(request)

    def test_matches_on_repeat_key_misses(self):
        """Regression test: the original trace in test_matches_extract_features_on_prefix
        never has a repeat-key cache miss (every repeat lookup is a hit, since
        nothing gets evicted), so it couldn't catch a decayed_frequency bug that
        only shows up when a previously-seen key misses again. Force eviction
        with a tiny capacity so repeat keys actually re-miss.
        """
        trace = [
            Request("a", 1), Request("b", 1), Request("c", 1),
            Request("a", 1), Request("d", 1), Request("a", 1),
        ]
        cache = LRUCache(1)
        metrics = Metrics()
        tracker = FeatureTracker()
        checked = 0
        for i, request in enumerate(trace):
            if not cache.contains(request.key):
                slow = extract_features(cache, request, trace[:i])
                fast = tracker.features(cache, request)
                self.assert_features_equal(slow, fast, msg=f"mismatch at i={i}")
                checked += 1
            step(cache, request, metrics, always_admit)
            tracker.observe(request)
        self.assertGreater(checked, 0)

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
