"""Reference checks for sets, edit costs, distributions and MinHash."""

import math
import unittest
from itertools import permutations

from comparisons import edit_distance, jaccard, jaccard_distance, kl, wasserstein
from minhash import estimate, sample_sets, signatures, study


class DiscreteTests(unittest.TestCase):
    def test_overlap(self):
        a, b = {"cache", "retry", "timeout"}, {"retry", "timeout", "worker", "queue"}
        self.assertEqual(jaccard(a, b), 0.4)
        self.assertEqual(jaccard_distance(a, b), 0.6)

    def test_empty_sets(self):
        self.assertEqual(jaccard(set(), set()), 1)
        self.assertEqual(jaccard(set(), {1}), 0)
        self.assertEqual(jaccard_distance(set(), set()), 0)

    def test_identical_and_disjoint(self):
        self.assertEqual(jaccard({1, 2}, {2, 1}), 1)
        self.assertEqual(jaccard({1}, {2}), 0)

    def test_one_edit(self):
        for a, b in (("cache", "caches"), ("cache", "cach"), ("cache", "coche")):
            self.assertEqual(edit_distance(a, b), 1)
            self.assertEqual(edit_distance(b, a), 1)

    def test_mixed_edits(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("ca", "ac"), 2)

    def test_empty_strings(self):
        self.assertEqual(edit_distance("", ""), 0)
        self.assertEqual(edit_distance("", "queue"), 5)
        self.assertEqual(edit_distance("retry", "retry"), 0)


class ProbabilityTests(unittest.TestCase):
    def test_direction_matters(self):
        a, b = (0.9, 0.1), (0.5, 0.5)
        self.assertAlmostEqual(kl(a, b), 0.368064207, places=8)
        self.assertAlmostEqual(kl(b, a), 0.510825624, places=8)

    def test_boundary(self):
        self.assertEqual(kl((1, 0), (0, 1)), math.inf)
        self.assertEqual(kl((1, 0), (1, 0)), 0)
        self.assertAlmostEqual(kl((1, 0), (0.5, 0.5)), math.log(2))

    def test_tiny_positive_mass(self):
        self.assertTrue(math.isfinite(kl((1.0, 0.0), (math.ulp(0.0), 1.0))))

    def test_cdf_examples(self):
        a, b = (0.5, 0.5, 0, 0), (0, 0, 0.5, 0.5)
        self.assertEqual(wasserstein(a, b), 2)
        self.assertEqual(wasserstein(b, a), 2)
        self.assertEqual(wasserstein((0.25,) * 4, b), 1)

    def test_uneven_grid(self):
        self.assertEqual(wasserstein((1, 0, 0), (0, 0.5, 0.5), (0, 2, 8)), 5)
        self.assertEqual(wasserstein((1,), (1,)), 0)

    def test_grid_validation(self):
        for grid in ((1, 1), (2, 1), (1,), (1, math.inf)):
            with self.assertRaises(ValueError):
                wasserstein((1, 0), (0, 1), grid)

    def test_wrong_probabilities(self):
        for p in ((), (0.3, 0.4), (-1, 2), (1.0,), (0, math.nan)):
            for fn in (kl, wasserstein):
                with self.assertRaises(ValueError):
                    fn(p, (0.5, 0.5))


class SketchTests(unittest.TestCase):
    def test_permutation_proof(self):
        a, b = {0, 1}, {1, 2}
        wins = sum(
            min(a | b, key=order.index) in a & b for order in permutations(range(3))
        )
        self.assertEqual(wins / 6, jaccard(a, b))

    def test_reproducible(self):
        rows = sample_sets()
        self.assertEqual(len(rows), 100)
        self.assertEqual(len(set(rows)), 100)
        self.assertEqual(
            signatures(rows, 5, 3), tuple(s[:5] for s in signatures(rows, 10, 3))
        )

    def test_exact_extremes(self):
        empty, a, b, c = signatures(
            (frozenset(), frozenset([2]), frozenset([3]), frozenset([2])), 50, 42
        )
        self.assertEqual(estimate(empty, empty), 1.0)
        self.assertEqual(estimate(empty, a), 0.0)
        self.assertEqual(estimate(a, c), 1.0)
        self.assertEqual(estimate(a, b), 0.0)

    def test_invalid_signature(self):
        with self.assertRaises(ValueError):
            signatures((), 0, 0)
        with self.assertRaises(ValueError):
            estimate((), ())
        with self.assertRaises(ValueError):
            estimate((1,), (1, 2))

    def test_full_study(self):
        trials = study()
        self.assertEqual([t.count for t in trials], [50, 100, 200])
        self.assertEqual(len(trials[0].exact), 4950)
        for t in trials:
            self.assertEqual(len(t.estimates), 4950)
            self.assertTrue(all(0 <= x <= 1 for x in t.estimates))
            self.assertLess(t.rmse, 0.08)
        self.assertAlmostEqual(trials[0].predicted_rmse, 2 * trials[2].predicted_rmse)
