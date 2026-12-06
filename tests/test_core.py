from itertools import combinations, product
import unittest

import numpy as np

from paired_reranking import conditional, design_variance, draw, exact_rates, intervals, moments, outranking_counts


class PairedRerankingTest(unittest.TestCase):
    def test_outranking_counts_and_ties(self):
        labels, counts = outranking_counts(
            [0.8, 0.9, 0.8, 0.1, 0.4],
            [0.7, 0.9, 0.8, 0.2, 0.1],
            [True, False, False, False, False],
            [4, 4, 4, 9, 9],
        )
        np.testing.assert_array_equal(labels, [4, 9])
        np.testing.assert_array_equal(counts, [[0, 1, 0, 1], [2, 0, 0, 0]])

    def test_exact_rates_and_variance_match_enumeration(self):
        codes = ([0, 1, 1, 3], [0, 1, 2, 2, 3])
        deploy, survey = (1, 2), (2, 4)
        cutoffs = np.asarray([1, 2, 3, 10])
        counts = np.array([np.bincount(values, minlength=4) for values in codes])
        outcomes = []
        for a, b in product(*(list(combinations(group, d)) for group, d in zip(codes, deploy, strict=True))):
            items = np.asarray(a + b)
            old = np.count_nonzero(items & 2) < cutoffs
            new = np.count_nonzero(items & 1) < cutoffs
            outcomes.append(np.stack((old, new, ~old & new, old & ~new, new.astype(int) - old), axis=-1))
        exact = exact_rates(counts, deploy, cutoffs)
        np.testing.assert_allclose(exact, np.mean(outcomes, axis=0), atol=5e-13)
        sizes = [len(group) for group in codes]
        surveys = product(*(list(combinations(group, m)) for group, m in zip(codes, survey, strict=True)))
        samples = np.array([[np.bincount(part, minlength=4) for part in parts] for parts in surveys])
        estimate, _, joint = moments(samples, deploy, cutoffs, reference=sizes)
        loss, variance = design_variance(counts, deploy, survey, cutoffs)
        np.testing.assert_allclose(exact[:, 3], loss, atol=5e-13)
        np.testing.assert_allclose(estimate.mean(axis=0), loss, atol=5e-13)
        np.testing.assert_allclose(estimate.var(axis=0), variance, atol=5e-13)
        np.testing.assert_allclose((estimate**2 - joint).mean(axis=0), variance, atol=5e-13)

    def test_conditional_census_and_draws(self):
        pilot = np.array([[1, 1, 0, 0], [0, 1, 0, 0]])
        remainder = np.array([[0, 1, 0, 1], [1, 0, 2, 1]])
        counts = pilot + remainder
        for cutoffs in ((1,), (1, 2)):
            actual = conditional(pilot, remainder, (4, 5), (1, 2), cutoffs)
            target = moments(counts, (1, 2), cutoffs)[0]
            np.testing.assert_allclose(actual, target, atol=5e-13)
        sampled = draw(np.random.default_rng(3), counts[None], (2, 4), trials=7)
        np.testing.assert_array_equal(sampled.sum(axis=-1), np.tile([[[2, 4]]], (7, 1, 1)))
        self.assertTrue((sampled <= counts).all())

    def test_one_sided_intervals_have_upper_endpoints(self):
        result = intervals([[0.05, 0.15], [0.2, 0.4]], [[0.01, 0.0], [0.0, -0.01]], one_sided=True)
        for lower, upper in result.values():
            self.assertIsNone(lower)
            self.assertEqual(upper.shape, (2,))
            self.assertTrue(np.all((upper >= 0) & (upper <= 1)))

    def test_invalid_quotas_raise(self):
        with self.assertRaises(ValueError):
            moments([[1, 0, 0, 0]], (1.5,))
        with self.assertRaises(ValueError):
            design_variance([[1, 0, 0, 0]], (1,), (2,))
        with self.assertRaises(ValueError):
            conditional([[0, 0, 0, 0]], [[1, 0, 0, 0]], (1,), (2,))


if __name__ == "__main__":
    unittest.main()
