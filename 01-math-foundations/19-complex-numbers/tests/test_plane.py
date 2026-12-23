import math
import unittest
from dataclasses import FrozenInstanceError

from main import matrix_check, orbit
from plane import Pair, roots, unit


class ArithmeticTests(unittest.TestCase):
    def test_add_subtract(self):
        z = Pair(2, 3)
        w = Pair(-1, 4)
        self.assertEqual(z + w, Pair(1, 7))
        self.assertEqual(z - w, Pair(3, -1))

    def test_reflected_scalars(self):
        z = Pair(2, 3)
        self.assertEqual(2 + z, Pair(4, 3))
        self.assertEqual(1 - z, Pair(-1, -3))
        self.assertEqual(-2 * z, Pair(-4, -6))
        self.assertEqual(z - 3, Pair(-1, 3))
        self.assertEqual(sum([z, -z]), Pair(0))

    def test_product(self):
        self.assertEqual(Pair(2, 3) * Pair(4, -1), Pair(11, 10))

    def test_quotient(self):
        z = Pair(5, 2) / Pair(1, -3)
        self.assertLess(abs(z - Pair(-0.1, 1.7)), 1e-14)

    def test_division_order(self):
        z = Pair(0, 1)
        self.assertEqual(2 / z, Pair(0, -2))
        self.assertEqual(z / 2, Pair(0, 0.5))

    def test_scaled_division(self):
        for scale in (1e-200, 1e200):
            z = Pair(scale, scale)
            self.assertEqual(z / z, Pair(1))

    def test_zero_denominator(self):
        with self.assertRaises(ZeroDivisionError):
            Pair(5, 1) / Pair(0)
        with self.assertRaises(ZeroDivisionError):
            1 / Pair(0)

    def test_conjugation(self):
        z = Pair(3, 4)
        self.assertEqual(z.conjugate().conjugate(), z)
        self.assertEqual(z * z.conjugate(), Pair(25))

    def test_quarter_turn(self):
        self.assertEqual(Pair(3, 4) * Pair(0, 1), Pair(-4, 3))

    def test_powers(self):
        i = Pair(0, 1)
        self.assertEqual(i**2, Pair(-1))
        self.assertEqual(i**101, i)
        self.assertEqual(i**-1, -i)
        self.assertEqual(i**0, Pair(1))

    def test_invalid_power(self):
        with self.assertRaises(TypeError):
            Pair(2) ** 0.5
        with self.assertRaises(ZeroDivisionError):
            Pair(0) ** -2

    def test_immutability(self):
        z = Pair(2)
        with self.assertRaises(FrozenInstanceError):
            z.real = 1

    def test_bad_value(self):
        for v in ("2", True, 1j, None):
            with self.assertRaises(TypeError):
                Pair(v)
        for v in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                Pair(1, v)

    def test_magnitude(self):
        self.assertEqual(abs(Pair(3, 4)), 5.0)
        self.assertTrue(math.isfinite(abs(Pair(1e200, 1e200))))


class GeometryTests(unittest.TestCase):
    def test_quadrants(self):
        for z, k in (
            (Pair(1, 1), 1),
            (Pair(-1, 1), 3),
            (Pair(-1, -1), -3),
            (Pair(1, -1), -1),
        ):
            self.assertAlmostEqual(z.phase(), k * math.pi / 4)

    def test_origin(self):
        self.assertEqual(Pair.polar(0, 3), Pair(0))
        with self.assertRaises(ValueError):
            Pair(0).phase()

    def test_polar_roundtrip(self):
        for z in (Pair(1, 4), Pair(-2, 5), Pair(-5, -6), Pair(0, -1), Pair(-4)):
            self.assertLess(abs(Pair.polar(abs(z), z.phase()) - z), 1e-13)

    def test_invalid_polar(self):
        for r, t in ((-1, 1), (math.nan, 0.1), (2, math.inf)):
            with self.assertRaises(ValueError):
                Pair.polar(r, t)

    def test_phase_wrap(self):
        z = unit(math.radians(170)) * unit(math.radians(150))
        self.assertAlmostEqual(math.degrees(z.phase()), -40.0)

    def test_euler_identity(self):
        self.assertLess(abs(unit(math.pi) + 1), 1e-14)

    def test_inverse_rotation(self):
        z = Pair(2, 3)
        for t in (0, 0.1, math.pi, -4.7):
            self.assertLess(abs(z * unit(t) * unit(-t) - z), 1e-13)

    def test_polygon(self):
        trail = orbit()
        self.assertEqual(len(trail), 13)
        for k, z in enumerate(trail):
            self.assertLess(abs(z - unit(math.pi * k / 6)), 1e-13)
            self.assertAlmostEqual(abs(z), 1.0)

    def test_matrix_agreement(self):
        self.assertLess(matrix_check(), 1e-13)

    def test_roots(self):
        for n in (2, 3, 8, 13):
            r = roots(n)
            self.assertLess(abs(sum(r)), 1e-12)
            for k, z in enumerate(r):
                self.assertAlmostEqual(abs(z), 1.0)
                self.assertLess(abs(z**n - 1), 1e-12)
                self.assertLess(abs(z * r[1] - r[(k + 1) % n]), 1e-12)

    def test_only_root(self):
        self.assertEqual(roots(1), (Pair(1),))

    def test_bad_root_count(self):
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                roots(n)
