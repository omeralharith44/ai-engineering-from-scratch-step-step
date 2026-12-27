import math
import unittest
from random import Random
from statistics import fmean, pvariance

from main import signal_demo
from processes import (
    brownian,
    diffuse,
    endpoints,
    langevin,
    metropolis,
    project_tone,
    walk,
)


class WalkTests(unittest.TestCase):
    def test_step_length(self):
        for dim in (1, 2):
            path = walk(100, dim, Random(1))
            self.assertEqual(len(path), 101)
            self.assertTrue(all(math.dist(a, b) == 1 for a, b in zip(path, path[1:])))

    def test_origin(self):
        self.assertEqual(walk(0, 2, Random(1)), [(0, 0)])

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            walk(1, 3, Random(1))

    def test_parity(self):
        self.assertTrue(
            all(n % 2 == 1 and abs(n) <= 31 for n in endpoints(31, 100, Random(0)))
        )

    def test_rms(self):
        values = endpoints(100, 10000, Random(9))
        self.assertAlmostEqual(math.sqrt(fmean(x * x for x in values)), 10, delta=0.25)

    def test_noise_scale(self):
        a = brownian(20, 0.25, Random(11))
        b = brownian(20, 1, Random(11))
        self.assertEqual([2 * v for v in a], b)

    def test_bad_time(self):
        for dt in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                brownian(1, dt, Random(0))


class SamplerTests(unittest.TestCase):
    def test_optimization(self):
        self.assertEqual(langevin(lambda x: x, 4, 3, 0.5, 0, Random(8)), [4, 2, 1, 0.5])

    def test_variance_bias(self):
        path = langevin(lambda x: x, 0, 40000, 0.5, 1, Random(1))
        self.assertAlmostEqual(pvariance(path[1000:]), 1 / (1 - 0.5 / 2), delta=0.06)

    def test_invalid_temperature(self):
        with self.assertRaises(ValueError):
            langevin(lambda x: x, 2, 5, 0.01, -1, Random(22))

    def test_unstable(self):
        with self.assertRaises(ArithmeticError):
            langevin(lambda x: math.inf, 0, 2, 0.4, 1, Random(2))

    def test_no_proposals(self):
        with self.assertRaises(ValueError):
            metropolis(lambda x: 0, 0, 0, 2, Random(1))

    def test_one_proposal(self):
        path, rate = metropolis(lambda x: 0, 0, 1, 1, Random(2))
        self.assertEqual((len(path), rate), (2, 1))

    def test_rejections_preserved(self):
        path, rate = metropolis(
            lambda x: 0 if x == 0 else -math.inf, 0, 10, 1, Random(3)
        )
        self.assertEqual(path, [0] * 11)
        self.assertEqual(rate, 0)

    def test_bad_start(self):
        with self.assertRaises(ValueError):
            metropolis(lambda x: -math.inf, 0, 1, 1, Random(3))

    def test_bad_density(self):
        with self.assertRaises(ValueError):
            metropolis(lambda x: 0 if x == 0 else math.nan, 0, 1, 1, Random(4))

    def test_same_seed(self):
        def run():
            return metropolis(lambda x: -x * x, 1, 100, 0.5, Random(3))

        self.assertEqual(run(), run())

    def test_gaussian(self):
        path, _ = metropolis(lambda x: -x * x / 2, 1, 20000, 2, Random(5))
        self.assertAlmostEqual(fmean(path), 0, delta=0.07)
        self.assertAlmostEqual(pvariance(path), 1, delta=0.08)


class SignalTests(unittest.TestCase):
    def test_retention(self):
        history, retained, _ = diffuse([1, 2], [0.1, 0.2], Random(1))
        self.assertEqual(len(history), 3)
        self.assertAlmostEqual(retained[-1], 0.72)

    def test_identity(self):
        self.assertEqual(diffuse([2], [0], Random(2)), ([[2], [2]], [1, 1], [0]))

    def test_invalid_schedule(self):
        for beta in (-0.01, 1, math.nan):
            with self.assertRaises(ValueError):
                diffuse([0], [beta], Random(0))

    def test_signal(self):
        for values in ([], [math.nan]):
            with self.assertRaises(ValueError):
                diffuse(values, [0.5], Random(1))

    def test_projection(self):
        x = [2 * math.cos(math.tau * i / 8) + 1 for i in range(8)]
        self.assertLess(math.dist(project_tone(x, 1), [v - 1 for v in x]), 1e-12)

    def test_invalid_bin(self):
        for k in (0, 2, 3):
            with self.assertRaises(ValueError):
                project_tone([1, 2, 3, 4], k)

    def test_recovery(self):
        history, _, exact, estimate = signal_demo()
        self.assertLess(math.dist(history[0], exact), 1e-11)
        self.assertLess(
            math.dist(history[0], estimate), math.dist(history[-1], history[0])
        )
