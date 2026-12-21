import math
import random
import unittest

from gram import gram_svd
from main import LATENCY, center, error
from svd import apply, basis, complete, dot, multiply, power_svd, transpose, unit

METHODS = (power_svd, gram_svd)


class FactorTests(unittest.TestCase):
    def check_factors(self, rows, rank):
        m, n = len(rows), len(rows[0])
        for method in METHODS:
            with self.subTest(method=method.__name__):
                f = method(rows)
                self.assertEqual(f.rank, rank)
                self.assertEqual(f.values, tuple(sorted(f.values, reverse=True)))
                self.assertTrue(all(s > 0 for s in f.values))
                self.assertLess(error(rows, f.reconstruct()), 1e-9)
                u, s, vt = f.full()
                self.assertEqual((len(u), len(u[0])), (m, m))
                self.assertEqual((len(s), len(s[0])), (m, n))
                self.assertEqual((len(vt), len(vt[0])), (n, n))
                self.assertLess(error(multiply(transpose(u), u), basis(m)), 1e-9)
                self.assertLess(error(multiply(vt, transpose(vt)), basis(n)), 1e-9)
                self.assertLess(error(rows, multiply(multiply(u, s), vt)), 1e-9)
                for left, value, right in zip(f.left, f.values, f.right, strict=True):
                    self.assertLess(
                        math.dist(apply(rows, right), [value * t for t in left]), 1e-9
                    )
                    self.assertLess(
                        math.dist(
                            apply(transpose(rows), left), [value * t for t in right]
                        ),
                        1e-9,
                    )

    def test_tall(self):
        self.check_factors(((1, 2), (3, 4), (4, 2)), 2)

    def test_wide(self):
        self.check_factors(((1, 2, 3), (4, 5, 6)), 2)

    def test_rank_deficient(self):
        self.check_factors(((1, 2, 3), (4, 5, 6), (7, 8, 9)), 2)

    def test_scalar_negative(self):
        self.check_factors(((-7,),), 1)
        self.assertEqual(power_svd(((-7,),)).values, (7,))

    def test_single_row(self):
        self.check_factors(((0, 3, 4),), 1)

    def test_single_column(self):
        self.check_factors(((0,), (-3,), (4,)), 1)

    def test_zero_matrix(self):
        self.check_factors(((0, 0, 0), (0, 0, 0)), 0)

    def test_repeated_singular_values(self):
        self.check_factors(((3, 4), (-4, 3)), 2)
        for method in METHODS:
            for value in method(((3, 4), (-4, 3))).values:
                self.assertAlmostEqual(value, 5)

    def test_rank_one_with_zero_column(self):
        self.check_factors(((0, 1, 1), (0, 2, 2), (0, -4, -4)), 1)

    def test_negative_determinant(self):
        a = ((1, 3), (2, -1))
        self.check_factors(a, 2)
        self.assertAlmostEqual(math.prod(power_svd(a).values), 7)

    def test_orthogonal_first_start(self):
        self.assertAlmostEqual(power_svd(((1, 0), (0, 6))).values[0], 6)

    def test_all_ones_would_miss_dominant_axis(self):
        a = ((3, -1), (-1, 3))
        self.assertAlmostEqual(power_svd(a).values[0], 4)

    def test_non_square_random(self):
        rng = random.Random(42)
        for m, n in ((3, 5), (5, 3), (4, 4)):
            a = tuple(tuple(rng.gauss(0, 1) for _ in range(n)) for _ in range(m))
            self.check_factors(a, min(m, n))

    def test_rescaling(self):
        for method in METHODS:
            for scale in (1e-150, 1e150):
                f = method(((3 * scale, 0), (0, 4 * scale)))
                self.assertAlmostEqual(f.values[0] / scale, 4)
                self.assertAlmostEqual(f.values[1] / scale, 3)
                self.assertAlmostEqual(f.retained(1), 16 / 25)

    def test_explicit_rank_cutoff(self):
        for method in METHODS:
            a = ((1, 0), (0, 1e-7))
            self.assertEqual(method(a, rtol=1e-5).rank, 1)
            self.assertEqual(method(a, rtol=1e-8).rank, 2)

    def test_convergence_guard(self):
        with self.assertRaises(ArithmeticError):
            power_svd(((2, 1), (0, 3)), max_steps=1)

    def test_iteration_budget(self):
        for budget in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                power_svd(((1,),), max_steps=budget)

    def test_invalid_matrices(self):
        for method in METHODS:
            for bad in ([], [[]], [[1], [2, 3]], [[math.nan]], [[math.inf]]):
                with self.assertRaises(ValueError):
                    method(bad)

    def test_invalid_tolerances(self):
        for method in METHODS:
            for rtol in (-1, 1, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    method([[1]], rtol=rtol)

    def test_unit_zero(self):
        with self.assertRaises(ValueError):
            unit((0, 0))

    def test_complete_empty(self):
        self.assertEqual(complete((), 3), basis(3))

    def test_dot_shape_mismatch(self):
        with self.assertRaises(ValueError):
            dot([1], [1, 2])


class TruncationTests(unittest.TestCase):
    def setUp(self):
        self.mean, self.x = center(LATENCY)
        self.f = power_svd(self.x)

    def test_gram(self):
        self.assertEqual(multiply(transpose(self.x), self.x), ((40, 32), (32, 40)))

    def test_pca_variances(self):
        self.assertAlmostEqual(self.f.values[0] ** 2 / 3, 24)
        self.assertAlmostEqual(self.f.values[1] ** 2 / 3, 8 / 3)

    def test_frobenius_identity(self):
        self.assertAlmostEqual(math.hypot(*self.f.values), math.sqrt(80))

    def test_retained_energy(self):
        self.assertAlmostEqual(self.f.retained(0), 0)
        self.assertAlmostEqual(self.f.retained(1), 0.9)
        self.assertAlmostEqual(self.f.retained(2), 1)

    def test_projection(self):
        reduced = self.f.reconstruct(1)
        expected = ((-3, -3), (-3, -3), (3, 3), (3, 3))
        self.assertLess(error(reduced, expected), 1e-10)

    def test_rank_one_residual(self):
        estimate = self.f.reconstruct(1)
        self.assertAlmostEqual(error(estimate, self.x) ** 2 / 8, 1)
        self.assertAlmostEqual(error(estimate, self.x), self.f.values[1])

    def test_tail_energy(self):
        f = power_svd(((3, 0, 0), (0, -4, 0), (0, 0, 12)))
        self.assertAlmostEqual(error(f.reconstruct(1), f.reconstruct()), 5)
        self.assertAlmostEqual(error(f.reconstruct(2), f.reconstruct()), 3)

    def test_rank_zero_shape(self):
        self.assertEqual(self.f.reconstruct(0), ((0, 0),) * 4)

    def test_impossible_rank(self):
        for k in (-1, 3, True, 0.7):
            with self.assertRaises(ValueError):
                self.f.reconstruct(k)
            with self.assertRaises(ValueError):
                self.f.retained(k)

    def test_zero_energy(self):
        with self.assertRaises(ValueError):
            power_svd([[0]]).retained(0)
