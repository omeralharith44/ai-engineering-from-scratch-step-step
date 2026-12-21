"""Events, probability distributions and the meaning of their units."""

import math
import unittest

from main import request_table
from probability import (
    bernoulli_pmf,
    categorical_pmf,
    check_pmf,
    conditional,
    independent,
    marginals,
    moments,
    normal_interval,
    normal_pdf,
    poisson_pmf,
    uniform_pdf,
)


class EventTests(unittest.TestCase):
    def test_cache_denominators(self):
        rows, cols = marginals(request_table())
        self.assertAlmostEqual(rows[0], 0.8)
        self.assertAlmostEqual(cols[1], 0.14)
        self.assertAlmostEqual(conditional(0.04, rows[0]), 0.05)
        self.assertAlmostEqual(conditional(0.10, rows[1]), 0.5)
        self.assertAlmostEqual(rows[0] * 0.05 + rows[1] * 0.5, cols[1])

    def test_impossible_condition_or_joint(self):
        for both, given in [(0, 0), (0.7, 0.1), (-1, 1), (0, 2), (math.nan, 1)]:
            with self.subTest(both=both, given=given), self.assertRaises(ValueError):
                conditional(both, given)

    def test_all_and_no_overlap(self):
        self.assertEqual(conditional(0.4, 0.4), 1)
        self.assertEqual(conditional(0, 0.4), 0)

    def test_rectangular_marginals(self):
        rows, cols = marginals([[0.1, 0.1, 0.3], [0.2, 0.0, 0.3]])
        self.assertEqual(rows, [0.5, 0.5])
        self.assertAlmostEqual(cols[0], 0.3)
        self.assertEqual(cols[1:], [0.1, 0.6])

    def test_bad_tables(self):
        for data in ([], [[]], [[0.5], [0.2, 0.3]], [[0.5]], [[-0.1, 1.1]]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                marginals(data)

    def test_same_marginals_different_dependence(self):
        first = [[0.25, 0.25], [0.25, 0.25]]
        second = [[0.5, 0.0], [0.0, 0.5]]
        self.assertEqual(marginals(first), marginals(second))
        self.assertTrue(independent(first))
        self.assertFalse(independent(second))
        self.assertFalse(independent(request_table()))

    def test_six_by_six_product(self):
        x = [0.4, 0.2, 0.1, 0.1, 0.1, 0.1]
        y = x[::-1]
        table = [[a * b for b in y] for a in x]
        self.assertTrue(independent(table))
        table[4][4] += 0.001
        table[4][5] -= 0.001
        self.assertFalse(independent(table))


class DistributionTests(unittest.TestCase):
    def test_invalid_pmf(self):
        for weights in ([], [1.2, -0.2], [0.999], [math.nan], [math.inf]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                check_pmf(weights)

    def test_bernoulli_support(self):
        self.assertEqual(
            [bernoulli_pmf(i, 0.25) for i in (-1, 0, 1, 2)], [0, 0.75, 0.25, 0]
        )
        with self.assertRaises(ValueError):
            bernoulli_pmf(1, 1.1)

    def test_categorical_never_wraps_negative_index(self):
        weights = [0.1, 0.2, 0.7]
        self.assertEqual([categorical_pmf(i, weights) for i in (-1, 2, 3)], [0, 0.7, 0])

    def test_poisson_normalization_and_formula(self):
        self.assertAlmostEqual(sum(poisson_pmf(k, 2) for k in range(40)), 1)
        self.assertAlmostEqual(poisson_pmf(3, 2), math.exp(-2) * 8 / 6)
        self.assertAlmostEqual(poisson_pmf(1000, 1000), 0.01261461135)

    def test_poisson_degenerate_rate_and_bounds(self):
        self.assertEqual([poisson_pmf(k, 0) for k in (-1, 0, 1)], [0, 1, 0])
        for rate in (-0.1, math.inf):
            with self.assertRaises(ValueError):
                poisson_pmf(1, rate)

    def test_moments_and_units(self):
        mean, var = moments([0, 100], [0.86, 0.14])
        self.assertAlmostEqual(mean, 14)
        self.assertAlmostEqual(var, 1204)
        self.assertEqual(moments([14, 14], [0.5, 0.5]), (14, 0))

    def test_moment_mismatches(self):
        for values in ([], [1, 2], [math.inf]):
            with self.assertRaises(ValueError):
                moments(values, [1])

    def test_uniform_density_can_exceed_one(self):
        self.assertEqual(uniform_pdf(0.2, 0, 0.5), 2)
        self.assertEqual(uniform_pdf(1, 0, 0.5), 0)
        self.assertEqual(uniform_pdf(0, 0, 0.5) * 0.5, 1)

    def test_invalid_scales(self):
        for scale in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                normal_pdf(0, 0, scale)
            with self.assertRaises(ValueError):
                uniform_pdf(0, 0, scale)
        with self.assertRaises(ValueError):
            normal_interval(2, 1, 0, 1)

    def test_normal_density_and_interval(self):
        self.assertAlmostEqual(normal_pdf(5, 5, 2), 0.19947114)
        self.assertAlmostEqual(normal_interval(3, 7, 5, 2), 0.68268949)
        self.assertEqual(normal_interval(5, 5, 5, 2), 0)
        self.assertEqual(normal_interval(-math.inf, math.inf, 1, 2), 1)

    def test_tail_symmetry(self):
        mass = normal_interval(9, 10, 0, 1)
        self.assertGreater(mass, 0)
        self.assertEqual(mass, normal_interval(-10, -9, 0, 1))
