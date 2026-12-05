"""Synthetic generator churn + backward compatibility."""
import unittest

from cache_research.synthetic import generate_zipf_trace


class SyntheticChurnTests(unittest.TestCase):
    def test_default_trace_length_and_catalog(self):
        trace = generate_zipf_trace(n_requests=200, n_objects=50, seed=7)
        self.assertEqual(len(trace), 200)
        self.assertTrue(all(int(r.key) < 50 for r in trace))

    def test_churn_phases_change_request_stream(self):
        base = generate_zipf_trace(n_requests=500, n_objects=40, seed=11, churn_phases=1)
        churn = generate_zipf_trace(n_requests=500, n_objects=40, seed=11, churn_phases=5)
        self.assertEqual(len(base), len(churn))
        self.assertNotEqual([r.key for r in base], [r.key for r in churn])

    def test_one_hit_introduces_new_ids(self):
        trace = generate_zipf_trace(
            n_requests=300, n_objects=20, seed=3, one_hit_fraction=0.2
        )
        keys = {int(r.key) for r in trace}
        self.assertTrue(any(k >= 20 for k in keys))


if __name__ == "__main__":
    unittest.main()
