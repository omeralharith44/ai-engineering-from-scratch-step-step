"""Reproducible simulation with deterministic checks at interval boundaries."""

import math
import random
import unittest
from statistics import fmean, pstdev
from unittest.mock import Mock

from sampling import (
    bernoulli,
    categorical,
    exponential,
    normal,
    sample_means,
    uniform,
    waiting_histogram,
)


class SamplingTests(unittest.TestCase):
    def test_bernoulli_limits(self):
        rng = random.Random(7)
        self.assertEqual(bernoulli(0, rng), 0)
        self.assertEqual(bernoulli(1, rng), 1)

    def test_categorical_boundaries_skip_zero_mass(self):
        rng = Mock()
        rng.random.side_effect = [0, 0.2499, 0.25, 0.9999]
        self.assertEqual(categorical([0, 0.25, 0, 0.75, 0], 4, rng), [1, 1, 3, 3])

    def test_unequal_categories(self):
        draws = categorical([0.2, 0.8], 10000, random.Random(1))
        self.assertAlmostEqual(fmean(draws), 0.8, delta=0.02)

    def test_zero_uniform_draw(self):
        rng = Mock()
        rng.random.return_value = 0
        self.assertEqual(uniform(2, 3, rng), 2)
        self.assertEqual(exponential(2, rng), 0)
        self.assertEqual(normal(3, 4, rng), 3)

    def test_inverse_cdf(self):
        rng = Mock()
        rng.random.return_value = 0.5
        self.assertAlmostEqual(exponential(2, rng), math.log(2) / 2)
        self.assertAlmostEqual(uniform(10, 30, rng), 20)

    def test_normal_moments(self):
        rng = random.Random(123)
        samples = [normal(2, 3, rng) for _ in range(10000)]
        self.assertAlmostEqual(fmean(samples), 2, delta=0.12)
        self.assertAlmostEqual(pstdev(samples), 3, delta=0.12)

    def test_histogram_matches_integrated_density(self):
        rows = waiting_histogram(2, 10000, 42)
        self.assertEqual(rows[-1][0], math.inf)
        self.assertAlmostEqual(sum(r[1] for r in rows), 1)
        self.assertAlmostEqual(sum(r[2] for r in rows), 1)
        self.assertAlmostEqual(rows[0][2], 1 - math.exp(-0.5))
        for _, observed, expected in rows:
            self.assertAlmostEqual(observed, expected, delta=0.015)

    def test_batch_means_match_stream(self):
        rng = random.Random(12)
        expected = [(rng.random() + rng.random()) / 2 for _ in range(5)]
        self.assertEqual(sample_means(2, 5, 12), expected)

    def test_batch_spread(self):
        samples = sample_means(30, 10000, 42)
        self.assertAlmostEqual(fmean(samples), 0.5, delta=0.003)
        self.assertAlmostEqual(pstdev(samples), 1 / math.sqrt(360), delta=0.002)

    def test_invalid_sampling_inputs(self):
        rng = random.Random(0)
        for fn, args in (
            (bernoulli, (-0.1, rng)),
            (categorical, ([1], -1, rng)),
            (uniform, (2, 2, rng)),
            (normal, (0, 0, rng)),
            (exponential, (0, rng)),
            (waiting_histogram, (2, 0, 1)),
            (sample_means, (1, 0, 1)),
            (sample_means, (0, 1, 1)),
        ):
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn(*args)
