import math
import random
import unittest

from plane import Pair, unit
from rotations import (
    dot,
    encoding,
    phasor,
    rates,
    rotate_features,
    samples,
    score,
    transform,
)


class SignalTests(unittest.TestCase):
    def test_quarter_period(self):
        self.assertLess(abs(phasor(2, 3, 1 / 12) - Pair(0, 2)), 1e-13)

    def test_initial_phase(self):
        self.assertLess(abs(phasor(1, 5, 0, math.pi) + 1), 1e-13)

    def test_single(self):
        self.assertEqual(transform([3]), (Pair(3),))
        self.assertEqual(transform([Pair(2, 4)], inverse=True), (Pair(2, 4),))

    def test_empty(self):
        with self.assertRaises(ValueError):
            transform([])

    def test_four_point(self):
        result = transform([1, 0, -1, 0])
        for z, expected in zip(result, (0, 2, 0, 2), strict=True):
            self.assertLess(abs(z - expected), 1e-13)

    def test_impulse(self):
        self.assertEqual(transform([1, 0, 0, 0]), (Pair(1),) * 4)

    def test_constant(self):
        result = transform([2] * 7)
        self.assertEqual(result[0], Pair(14))
        self.assertTrue(all(abs(z) < 1e-12 for z in result[1:]))

    def test_nyquist(self):
        result = transform([1, -1] * 4)
        self.assertLess(abs(result[4] - 8), 1e-12)

    def test_complex_direction(self):
        spectrum = transform([unit(math.tau * n / 9) for n in range(9)])
        for k, z in enumerate(spectrum):
            self.assertLess(abs(z - (9 if k == 1 else 0)), 1e-12)

    def test_known_spectrum(self):
        expected = {3: -16, 7: -8, 25: 8, 29: 16}
        for k, z in enumerate(transform(samples())):
            self.assertLess(abs(z - Pair(0, expected.get(k, 0))), 1e-12)

    def test_conjugate_symmetry(self):
        spectrum = transform(samples())
        for k, z in enumerate(spectrum):
            self.assertLess(abs(z.conjugate() - spectrum[-k]), 1e-12)

    def test_delay(self):
        signal = samples()
        original = transform(signal)
        later = transform(signal[-1:] + signal[:-1])
        for k, z in enumerate(original):
            self.assertLess(
                abs(later[k] - z * unit(-math.tau * k / len(signal))), 1e-12
            )
        self.assertAlmostEqual(math.degrees((later[3] / original[3]).phase()), -33.75)

    def test_complex_roundtrip(self):
        rng = random.Random(119)
        for n in (2, 3, 5, 8, 9, 20, 31):
            signal = [Pair(rng.random(), rng.random()) for _ in range(n)]
            result = transform(transform(signal), inverse=True)
            self.assertLess(
                max(abs(z - w) for z, w in zip(signal, result, strict=True)), 1e-12
            )


class PositionTests(unittest.TestCase):
    def test_rates(self):
        self.assertEqual(rates(8), (1.0, 0.1, 0.01, 0.001))

    def test_sine_then_cosine(self):
        self.assertEqual(encoding(0, 4), (0.0, 1.0, 0.0, 1.0))
        self.assertAlmostEqual(encoding(1, 4)[0], math.sin(1.0))

    def test_width(self):
        for n in (-1, 0, 3, True, 1.5):
            with self.assertRaises(ValueError):
                rates(n)
        with self.assertRaises(ValueError):
            rotate_features([1, 2, 3], 2)

    def test_norm(self):
        q = (3, 2, -4, 1)
        self.assertAlmostEqual(math.hypot(*q), math.hypot(*rotate_features(q, 12)))

    def test_reverse(self):
        q = (3, 2, -4, 1)
        recovered = rotate_features(rotate_features(q, 15), -15)
        self.assertLess(math.dist(q, recovered), 1e-13)

    def test_sign(self):
        q, k = Pair(2, 1), Pair(1, 2)
        self.assertAlmostEqual(score(q, k, 1, 3, math.pi / 4), -3.0)
        self.assertAlmostEqual(score(q, k, 3, 1, math.pi / 4), 3.0)

    def test_relative(self):
        q = (2, 1, 5, -3)
        k = (1, 2, 4, 2)
        for m, n in ((0, 0), (1, 3), (6, 8), (5, 1)):
            result = dot(rotate_features(q, m), rotate_features(k, n))
            self.assertAlmostEqual(result, dot(q, rotate_features(k, n - m)))

    def test_strict_dot(self):
        with self.assertRaises(ValueError):
            dot([1], [2, 3])
