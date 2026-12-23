import math
import random
import unittest

from descriptive import mean, median, stdev
from experiments import ab_study, precision, sample_means
from inference import differences
from main import PAIRS, A, B
from resampling import bootstrap, mean_change


class ResamplingTests(unittest.TestCase):
    def test_pairing_matches_resampled_differences(self):
        a = bootstrap(PAIRS, mean_change, draws=200)
        b = bootstrap(differences(A, B), mean, draws=200)
        self.assertEqual(a, b)
        self.assertEqual(a.estimate, -2.0)

    def test_a_shared_offset_cancels(self):
        pairs = [(i, i + 2) for i in (1, 10, 100, 1000)]
        result = bootstrap(pairs, mean_change, draws=40)
        self.assertEqual(result.interval(), (2.0, 2.0))
        self.assertEqual(result.se, 0)

    def test_draws_with_replacement(self):
        result = bootstrap([0, 2], mean, draws=100)
        self.assertEqual(set(result.replicates), {0.0, 1.0, 2.0})

    def test_rng_is_local(self):
        state = random.getstate()
        a = bootstrap([1, 2, 3], median, draws=50, seed=25)
        b = bootstrap([1, 2, 3], median, draws=50, seed=25)
        self.assertEqual(a, b)
        self.assertEqual(random.getstate(), state)

    def test_bootstrap_standard_error(self):
        boot = bootstrap(PAIRS, mean_change)
        self.assertAlmostEqual(boot.se, math.sqrt(3.5 / 8), delta=0.025)

    def test_bad_bootstrap(self):
        for data, count in (([], 20), ([1], 20), ([1, 2], 0), ([1, 2], True)):
            with self.assertRaises(ValueError):
                bootstrap(data, mean, draws=count)
        with self.assertRaises(ValueError):
            bootstrap([1, 2], lambda x: math.inf)
        with self.assertRaises(ValueError):
            bootstrap([1, 2], mean, draws=10).interval(1)


class ExperimentTests(unittest.TestCase):
    def test_precision(self):
        small, large = precision(16), precision(1600)
        self.assertEqual(small.estimate, large.estimate)
        self.assertAlmostEqual(small.se / large.se, 10)
        self.assertLess(large.p, 0.05)
        self.assertGreater(small.p, 0.05)

    def test_extreme_shift(self):
        trial = ab_study(10, -100, repetitions=30)
        self.assertEqual(trial.rate, 1.0)

    def test_reproducible_simulations(self):
        self.assertEqual(
            ab_study(20, 0, repetitions=12), ab_study(20, 0, repetitions=12)
        )

    def test_averages_become_more_precise(self):
        estimates = sample_means(36)
        self.assertAlmostEqual(mean(estimates), 40, delta=1.0)
        self.assertAlmostEqual(stdev(estimates), 40 / 6, delta=0.5)

    def test_invalid_experiments(self):
        for action in (
            lambda: ab_study(1, 0),
            lambda: ab_study(8, 0, alpha=1),
            lambda: sample_means(0),
            lambda: precision(1),
        ):
            with self.assertRaises(ValueError):
                action()
