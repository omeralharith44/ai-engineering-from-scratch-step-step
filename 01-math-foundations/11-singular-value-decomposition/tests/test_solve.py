import math
import unittest

from gram import gram_svd
from main import DESIGN, OBSERVED, error
from svd import apply, basis, multiply, power_svd, transpose


class InverseTests(unittest.TestCase):
    def test_four_pseudoinverse_identities(self):
        for method in (power_svd, gram_svd):
            for a in (DESIGN, transpose(DESIGN), ((1, 2), (2, 4)), ((0, 0),)):
                with self.subTest(method=method.__name__, a=a):
                    inverse = method(a).pseudoinverse()
                    ab = multiply(a, inverse)
                    ba = multiply(inverse, a)
                    self.assertLess(error(multiply(ab, a), a), 1e-10)
                    self.assertLess(error(multiply(ba, inverse), inverse), 1e-10)
                    self.assertLess(error(ab, transpose(ab)), 1e-10)
                    self.assertLess(error(ba, transpose(ba)), 1e-10)

    def test_ordinary_inverse(self):
        a = ((3, 1), (1, 3))
        inverse = power_svd(a).pseudoinverse()
        self.assertLess(error(multiply(a, inverse), basis(2)), 1e-10)

    def test_line_fit(self):
        slope, intercept = power_svd(DESIGN).solve(OBSERVED)
        self.assertAlmostEqual(slope, 1.5)
        self.assertAlmostEqual(intercept, 5 / 3)

    def test_normal_residual(self):
        x = power_svd(DESIGN).solve(OBSERVED)
        residual = tuple(p - y for p, y in zip(apply(DESIGN, x), OBSERVED, strict=True))
        self.assertAlmostEqual(math.hypot(*residual) ** 2, 1 / 6)
        self.assertLess(math.hypot(*apply(transpose(DESIGN), residual)), 1e-10)

    def test_underdetermined(self):
        x = power_svd(((1, 1),)).solve((6,))
        self.assertLess(math.dist(x, (3, 3)), 1e-10)
        self.assertLess(math.hypot(*x), math.hypot(4, 2))

    def test_singular_minimum_norm(self):
        x = power_svd(((1, 2), (2, 4))).solve((3, 6))
        self.assertLess(math.dist(x, (0.6, 1.2)), 1e-10)

    def test_zero_operator(self):
        self.assertEqual(power_svd(((0, 0, 0),)).solve([13]), (0, 0, 0))

    def test_relative_cutoff(self):
        f = power_svd(((1000, 0), (0, 0.001)))
        self.assertAlmostEqual(f.solve((0, 0.002))[1], 2)
        self.assertEqual(f.solve((0, 0.002), rtol=1e-5)[1], 0)

    def test_invalid_target(self):
        f = power_svd(DESIGN)
        for b in ((2,), (1, 2, math.nan), (1, math.inf, 3)):
            with self.assertRaises(ValueError):
                f.solve(b)

    def test_invalid_inverse_tolerance(self):
        with self.assertRaises(ValueError):
            power_svd(DESIGN).pseudoinverse(-1)
