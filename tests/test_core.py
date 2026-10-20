import unittest
from cache_research.core import Request, LRUCache, replay, counterfactual, size_threshold

class CoreTests(unittest.TestCase):
    def test_multieviction(self):
        c = LRUCache(10)
        replay(c, [Request('a', 3), Request('b', 3), Request('c', 3), Request('d', 8)])
        self.assertEqual(list(c.items.items()), [('d', 8)])
        self.assertEqual(c.used_bytes, 8)

    def test_oversize(self):
        c = LRUCache(10)
        m = replay(c, [Request('big', 11), Request('big', 11)])
        self.assertEqual(m.hits, 0)
        self.assertEqual(m.admitted_bytes, 0)

    def test_hit_updates_recency(self):
        c = LRUCache(2)
        replay(c, [Request('a', 1), Request('b', 1), Request('a', 1), Request('c', 1)])
        self.assertEqual(list(c.items), ['a', 'c'])

    def test_positive_net_benefit(self):
        c = LRUCache(2)
        result = counterfactual(c, Request('a', 1), [Request('a', 1)])
        self.assertEqual(result.net_hit_benefit, 1)
        self.assertFalse(c.contains('a'))  # source state unchanged

    def test_negative_net_benefit_displacement(self):
        c = LRUCache(2)
        replay(c, [Request('a', 1), Request('b', 1)])
        # Admitting c evicts a; rejecting c preserves a. For one future a access,
        # continuation admits a after the miss in admit branch, so difference -1.
        result = counterfactual(c, Request('c', 1), [Request('a', 1)])
        self.assertEqual(result.net_hit_benefit, -1)

    def test_size_admission(self):
        c = LRUCache(10)
        m = replay(c, [Request('a', 8), Request('b', 3), Request('b', 3)], size_threshold(4))
        self.assertEqual(m.hits, 1)
        self.assertEqual(m.admitted_bytes, 3)

    
    def test_net_byte_hit_benefit(self):
        cache = LRUCache(10)

        # Initial admission of A produces a future hit worth 7 bytes.
        incoming = Request("A", 7)
        future = [Request("A", 7)]

        result = counterfactual(
            cache,
            incoming,
            future,
        )

        self.assertEqual(result.net_hit_benefit, 1)
        self.assertEqual(result.net_byte_hit_benefit, 7)

        self.assertEqual(result.admit_hit_bytes, 7)
        self.assertEqual(result.reject_hit_bytes, 0)

        # Original cache remains unchanged
        self.assertFalse(cache.contains("A"))
        self.assertEqual(cache.used_bytes, 0)


if __name__ == '__main__':
    unittest.main()
