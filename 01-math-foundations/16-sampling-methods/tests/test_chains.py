import math
import unittest
from random import Random
from statistics import fmean

from chains import (
    conditional,
    correlated,
    correlation,
    gibbs,
    lag_one,
    log_target,
    metropolis,
)


class WalkTests(unittest.TestCase):
    def test_rejections_repeat_state(self):
        def isolated(x, y):
            return 0 if (x, y) == (1.0, 2.0) else -math.inf

        result = metropolis(
            Random(3), isolated, 10, start=(1.0, 2.0), warmup=3, scale=1.0
        )
        self.assertEqual(result.accepted, 0)
        self.assertEqual(result.states, ((1.0, 2.0),) * 10)

    def test_warmup_is_discarded(self):
        first = metropolis(Random(4), log_target, 50, warmup=0, scale=1.0)
        last = metropolis(Random(4), log_target, 35, warmup=15, scale=1.0)
        self.assertEqual(first.states[15:], last.states)
        self.assertTrue(0 <= last.rate <= 1)

    def test_unknown_constant_cancels(self):
        a = metropolis(Random(6), log_target, 100, warmup=10, scale=1.0)
        b = metropolis(
            Random(6), lambda x, y: log_target(x, y) + 123, 100, warmup=10, scale=1.0
        )
        self.assertEqual(a, b)

    def test_unit_normal_target(self):
        chain = metropolis(
            Random(7), lambda x, y: -(x * x + y * y) / 2, 12000, scale=1.3
        )
        self.assertAlmostEqual(
            fmean(x * x + y * y for x, y in chain.states), 2, delta=0.17
        )

    def test_bad_walk(self):
        for scale, warmup in ((0, 0), (1, -2), (math.inf, 2)):
            with self.assertRaises(ValueError):
                metropolis(Random(), log_target, 10, scale=scale, warmup=warmup)

    def test_bad_target(self):
        with self.assertRaises(ValueError):
            metropolis(Random(), lambda x, y: -math.inf, 10, scale=1)
        with self.assertRaises(ValueError):
            metropolis(Random(), lambda x, y: 0 if x == 0 else math.nan, 10, scale=1)


class GibbsTests(unittest.TestCase):
    def test_conditional_by_density_ratio(self):
        for y in (0, 1, 2, 4):
            mean, sd = conditional(y)
            self.assertAlmostEqual(log_target(mean + sd, y) - log_target(mean, y), -0.5)

    def test_symmetry(self):
        self.assertAlmostEqual(log_target(1, 3), log_target(3, 1))
        path = gibbs(Random(37), conditional, 12000)
        self.assertAlmostEqual(fmean(x > y for x, y in path), 0.5, delta=0.07)

    def test_gaussian_correlation(self):
        for rho in (-0.8, 0, 0.8):
            self.assertAlmostEqual(
                correlation(gibbs(Random(77), correlated(rho), 12000)), rho, delta=0.04
            )

    def test_bad_correlation_parameter(self):
        for rho in (-1, 1, math.nan):
            with self.assertRaises(ValueError):
                correlated(rho)

    def test_lag(self):
        self.assertAlmostEqual(lag_one(((0, 0), (1, 0), (2, 0), (3, 0))), 1)
        with self.assertRaises(ValueError):
            lag_one(((1, 2),) * 8)
