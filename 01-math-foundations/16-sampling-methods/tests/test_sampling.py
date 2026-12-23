import math
import unittest
from random import Random
from statistics import fmean, median, pstdev

from experiments import direct_draws
from main import replay, stratified_latency
from sampling import (
    BETA_PEAK,
    beta_density,
    cauchy_quantile,
    estimate_pi,
    exponential_quantile,
    importance,
    integral,
    normal_pair,
    open_unit,
    reject_uniform,
    uniform,
)


class DrawTests(unittest.TestCase):
    def test_uniform_mapping(self):
        self.assertEqual(uniform(Random(9), 2, 5), 2 + 3 * Random(9).random())

    def test_invalid_interval(self):
        for lo, hi in ((0, 0), (1, -1), (-math.inf, 1)):
            with self.assertRaises(ValueError):
                uniform(Random(), lo, hi)

    def test_zero_draw_retried(self):
        class Fixed(Random):
            draws = iter([0.0, 0.25])

            def random(self):
                return next(self.draws)

        self.assertEqual(open_unit(Fixed()), 0.25)

    def test_exponential_cdf_round_trip(self):
        for u in (0, 1e-20, 0.25, 0.999999):
            x = exponential_quantile(u, 0.025)
            self.assertTrue(math.isclose(-math.expm1(-x / 40), u, rel_tol=1e-14))

    def test_invalid_exponential(self):
        for u, rate in ((1, 1), (-1, 1), (0.4, 0), (0.2, -1), (0.2, math.nan)):
            with self.assertRaises(ValueError):
                exponential_quantile(u, rate)

    def test_cauchy_quartiles(self):
        for u, x in ((0.25, -1), (0.5, 0), (0.75, 1)):
            self.assertAlmostEqual(cauchy_quantile(u), x)

    def test_cauchy_endpoints(self):
        for u in (0, 1, math.nan):
            with self.assertRaises(ValueError):
                cauchy_quantile(u)

    def test_box_muller_radius(self):
        rng = Random(3)
        for _ in range(25):
            reference = Random()
            reference.setstate(rng.getstate())
            a, b = normal_pair(rng)
            self.assertAlmostEqual(a * a + b * b, -2 * math.log(reference.random()))

    def test_normal_moments(self):
        rng = Random(4)
        samples = [x for _ in range(10000) for x in normal_pair(rng)]
        self.assertAlmostEqual(fmean(samples), 0, delta=0.04)
        self.assertAlmostEqual(pstdev(samples), 1, delta=0.04)


class RejectionTests(unittest.TestCase):
    def test_maximum(self):
        self.assertAlmostEqual(BETA_PEAK, 2.4576)
        self.assertTrue(
            all(beta_density(i / 1000) <= BETA_PEAK for i in range(-1, 1002))
        )

    def test_rectangle(self):
        result = reject_uniform(Random(2), lambda x: 1, 0, 1, 1, 100)
        self.assertEqual(result.rate, 1)
        self.assertEqual(len(result.samples), 100)

    def test_bad_envelope(self):
        for height in (-1, 2, math.nan):
            with self.assertRaises(ValueError):
                reject_uniform(Random(2), lambda x: height, 0, 1, 1, 3)

    def test_budget(self):
        with self.assertRaises(RuntimeError):
            reject_uniform(Random(3), lambda x: 0, 0, 1, 1, 3, max_attempts=4)

    def test_experiments(self):
        cauchy, beta = direct_draws()
        self.assertAlmostEqual(median(cauchy), 0, delta=0.06)
        self.assertAlmostEqual(
            fmean(abs(x) > 10 for x in cauchy),
            1 - 2 * math.atan(10) / math.pi,
            delta=0.015,
        )
        self.assertAlmostEqual(fmean(beta.samples), 2 / 7, delta=0.01)
        self.assertAlmostEqual(beta.rate, 1 / BETA_PEAK, delta=0.02)


class EstimationTests(unittest.TestCase):
    def test_weighting_by_hand(self):
        result = importance([(20, 1.8), (120, 0.2)])
        self.assertEqual(result.raw, 70)
        self.assertEqual(result.weighted, 30)
        self.assertEqual(result.normalized, 30)
        self.assertAlmostEqual(result.ess, 4 / 3.28)

    def test_normalized_scale_cancels(self):
        first = importance([(4, 1), (7, 2)])
        other = importance([(4, 3), (7, 6)])
        self.assertEqual(first.normalized, other.normalized)
        self.assertAlmostEqual(first.ess, other.ess)
        self.assertEqual(first.weighted * 3, other.weighted)

    def test_equal_weights(self):
        self.assertAlmostEqual(importance([(1, 1)] * 20).ess, 20)

    def test_invalid_weights(self):
        for data in ([], [(1, -1)], [(3, 0)], [(1, math.nan)], [(math.inf, 1)]):
            with self.assertRaises(ValueError):
                importance(data)

    def test_missing_support(self):
        for prob in (0, 1):
            with self.assertRaises(ValueError):
                list(replay(Random(), 10, prob))

    def test_replay(self):
        result = importance(replay(Random(16), 10000))
        self.assertAlmostEqual(result.raw, 70, delta=2)
        self.assertAlmostEqual(result.weighted, 30, delta=1)
        self.assertAlmostEqual(result.normalized, 30, delta=1)

    def test_fixed_allocation(self):
        self.assertAlmostEqual(stratified_latency(Random(2), 10000), 30, delta=0.4)
        with self.assertRaises(ValueError):
            stratified_latency(Random(), 3)

    def test_constant_integral(self):
        for mode in (True, False):
            self.assertAlmostEqual(
                integral(Random(), lambda x: 4.0, -1, 2, 50, stratified=mode), 12.0
            )

    def test_one_per_interval(self):
        seen = []

        def record(x):
            seen.append(int(x * 32))
            return x

        integral(Random(5), record, 0, 1, 32, stratified=True)
        self.assertEqual(seen, list(range(32)))

    def test_area_pi(self):
        self.assertAlmostEqual(estimate_pi(Random(8), 50000), math.pi, delta=0.04)

    def test_invalid_counts(self):
        for n in (0, -1, True, 1.2):
            with self.assertRaises(ValueError):
                estimate_pi(Random(), n)
