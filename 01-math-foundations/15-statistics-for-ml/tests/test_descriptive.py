import math
import unittest

from descriptive import (
    covariance_matrix,
    describe,
    mean,
    median,
    modes,
    pearson,
    percentile,
    ranks,
    spearman,
    stdev,
    variance,
)
from main import REQUESTS


class SummaryTests(unittest.TestCase):
    def test_mean_and_median(self):
        self.assertEqual(mean(REQUESTS), 40)
        self.assertEqual(median(REQUESTS), 22)

    def test_even_median(self):
        self.assertEqual(median([20, 10, 0, 4]), 7)

    def test_tail_interpolation(self):
        summary = describe(reversed(REQUESTS))
        self.assertAlmostEqual(summary.p95, 94.4)
        self.assertAlmostEqual(summary.p99, 108.48)

    def test_interquartile_range(self):
        summary = describe(REQUESTS)
        self.assertEqual(
            (summary.q1, summary.q3, summary.iqr, summary.span), (22, 24, 2, 92)
        )

    def test_modes_preserve_ties(self):
        self.assertEqual(modes([3, 2, 3, 1, 2]), (2, 3))
        self.assertEqual(modes([2, 4, 6]), ())

    def test_endpoints(self):
        self.assertEqual(percentile([5, 7, 2], 0), 2)
        self.assertEqual(percentile([5, 7, 2], 100), 7)

    def test_population_and_sample(self):
        self.assertAlmostEqual(variance(REQUESTS, sample=False), 1297.6)
        self.assertEqual(variance(REQUESTS), 1622)
        self.assertEqual(stdev([12, 14, 16]), 2)

    def test_large_offset(self):
        self.assertEqual(variance([1e12 + i for i in range(3)]), 1.0)

    def test_decimal_constants(self):
        self.assertEqual(variance([0.1] * 3), 0.0)

    def test_singleton(self):
        self.assertEqual(variance([9], sample=False), 0.0)
        self.assertEqual(percentile([9], 81), 9)
        with self.assertRaises(ValueError):
            variance([9])

    def test_empty(self):
        for function in (mean, median, variance, describe, modes):
            with self.subTest(function=function), self.assertRaises(ValueError):
                function([])

    def test_invalid_data(self):
        for value in (math.inf, math.nan, -math.inf):
            with self.assertRaises(ValueError):
                describe([2, value])

    def test_bad_percentile(self):
        for p in (-1, 101, math.nan):
            with self.assertRaises(ValueError):
                percentile(REQUESTS, p)


class AssociationTests(unittest.TestCase):
    def test_observations_as_rows(self):
        self.assertEqual(covariance_matrix([(1, 0), (2, 2), (3, 4)]), ((1, 2), (2, 4)))

    def test_covariance_from_prior_lab(self):
        matrix = covariance_matrix([(26, 38), (28, 36), (32, 44), (34, 42)])
        self.assertEqual(matrix, ((40 / 3, 32 / 3), (32 / 3, 40 / 3)))

    def test_perfect_lines(self):
        self.assertAlmostEqual(pearson([2, 4, 6], [3, 5, 7]), 1)
        self.assertAlmostEqual(pearson([2, 4, 6], [7, 5, 3]), -1)

    def test_pearson_is_centered_cosine(self):
        x, y = [1, 2, 3, 4], [1, 4, 9, 16]
        self.assertAlmostEqual(pearson(x, y), 25 / math.sqrt(5 * 129))
        self.assertAlmostEqual(spearman(x, y), 1)

    def test_tied_ranks(self):
        self.assertEqual(ranks([40, 10, 20, 20, 40]), (4.5, 1, 2.5, 2.5, 4.5))
        self.assertAlmostEqual(spearman([1, 1, 3], [2, 2, 9]), 1)

    def test_unrelated_linear_score_can_hide_structure(self):
        x = (-2, -1, 0, 1, 2)
        self.assertAlmostEqual(pearson(x, [v * v for v in x]), 0.0)

    def test_constant_feature(self):
        for fn in (pearson, spearman):
            with self.assertRaises(ValueError):
                fn([0.1] * 3, [1, 2, 3])

    def test_missing_observation(self):
        with self.assertRaises(ValueError):
            pearson([1, 2], [3, 4, 5])

    def test_bad_matrix(self):
        for data in ([], [(1,)], [(1, 2), (3,)], [(), ()]):
            with self.assertRaises(ValueError):
                covariance_matrix(data)
