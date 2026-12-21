import math
import random
import unittest

from main import LATENCIES, rings
from pca import PCA, covariance, dot, eigenpairs, mse, rbf_scores


class GeometryTests(unittest.TestCase):
    def test_column_means(self):
        self.assertEqual(covariance(LATENCIES)[0], (10, 10))

    def test_sample_covariance(self):
        _, c = covariance(LATENCIES)
        self.assertEqual(c, ((40 / 3, 32 / 3), (32 / 3, 40 / 3)))

    def test_negative_covariance(self):
        self.assertEqual(covariance([(1, 3), (2, 2), (3, 1)])[1], ((1, -1), (-1, 1)))

    def test_covariance_needs_two_rows(self):
        with self.assertRaises(ValueError):
            covariance([(1, 2)])

    def test_invalid_table(self):
        for rows in ([], [[], []], [[1], [1, 2]], [[1], [math.nan]], [[1], [math.inf]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                PCA.fit(rows)

    def test_nonsquare_or_asymmetric(self):
        for matrix in ([[1, 2]], [[1, 3], [2, 4]]):
            with self.assertRaises(ValueError):
                eigenpairs(matrix)

    def test_diagonal_order(self):
        values, axes = eigenpairs([[1, 0], [0, 3]])
        self.assertEqual(values, (3, 1))
        self.assertEqual(axes[0], (0, 1))

    def test_eigen_equation(self):
        matrix = ((3, 1, 2), (1, 5, -3), (2, -3, 4))
        values, axes = eigenpairs(matrix)
        self.assertAlmostEqual(sum(values), 12)
        for v, axis in zip(values, axes, strict=True):
            for a, row in zip(axis, matrix, strict=True):
                self.assertAlmostEqual(dot(row, axis), v * a, places=10)

    def test_orthonormal_axes(self):
        _, axes = eigenpairs(((3, 1, 2), (1, 5, -3), (2, -3, 4)))
        for i, a in enumerate(axes):
            for j, b in enumerate(axes):
                self.assertAlmostEqual(dot(a, b), float(i == j))

    def test_tied_eigenvalues(self):
        model = PCA.fit(((0, 1), (0, -1), (1, 0), (-1, 0)))
        self.assertAlmostEqual(model.explained(1), 0.5)


class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.model = PCA.fit(LATENCIES)

    def test_spectrum(self):
        self.assertAlmostEqual(self.model.variances[0], 24)
        self.assertAlmostEqual(self.model.variances[1], 8 / 3)

    def test_fraction(self):
        self.assertAlmostEqual(self.model.explained(1), 0.9)
        self.assertEqual(self.model.explained(2), 1)

    def test_projection_collides(self):
        scores = self.model.transform(LATENCIES, 1)
        self.assertAlmostEqual(abs(scores[0][0]), 3 * math.sqrt(2))
        self.assertAlmostEqual(scores[0][0], scores[1][0])
        self.assertAlmostEqual(scores[2][0], scores[3][0])

    def test_reconstruction(self):
        rows = self.model.inverse_transform(self.model.transform(LATENCIES, 1))
        self.assertAlmostEqual(mse(rows, LATENCIES), 1)
        self.assertAlmostEqual(mse(rows, ((7, 7), (7, 7), (13, 13), (13, 13))), 0)

    def test_full_round_trip(self):
        restored = self.model.inverse_transform(self.model.transform(LATENCIES, 2))
        self.assertLess(mse(restored, LATENCIES), 1e-26)

    def test_residual_is_orthogonal(self):
        estimate = self.model.inverse_transform(self.model.transform(LATENCIES, 1))
        for original, row in zip(LATENCIES, estimate, strict=True):
            residual = tuple(x - y for x, y in zip(original, row, strict=True))
            self.assertAlmostEqual(dot(residual, self.model.axes[0]), 0)

    def test_new_input_uses_training_mean(self):
        (score,) = self.model.transform([(11, 11)], 1)
        self.assertAlmostEqual(abs(score[0]), math.sqrt(2))

    def test_translation(self):
        rows = [(x + 50, y - 100) for x, y in LATENCIES]
        self.assertEqual(PCA.fit(rows).variances, self.model.variances)

    def test_translation_of_mean_to_zero(self):
        self.assertEqual(self.model.transform([(10, 10)], 2), ((0, 0),))

    def test_one_feature(self):
        rows = [(2,), (3,), (4,)]
        model = PCA.fit(rows)
        self.assertEqual(model.variances, (1,))
        self.assertEqual(model.inverse_transform(model.transform(rows, 1)), tuple(rows))

    def test_rank_one(self):
        rows = [(0, 1, 2), (1, 3, 5), (2, 5, 8)]
        self.assertAlmostEqual(PCA.fit(rows).explained(1), 1)

    def test_zero_variance(self):
        with self.assertRaises(ValueError):
            PCA.fit([(3, 3), (3, 3)])

    def test_threshold(self):
        self.assertEqual(self.model.components_for(0.9), 1)
        self.assertEqual(self.model.components_for(0.95), 2)
        self.assertEqual(self.model.components_for(1), 2)

    def test_invalid_threshold(self):
        for value in (0, -1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                self.model.components_for(value)

    def test_bad_component_count(self):
        for k in (0, -1, 1.5, True, 3):
            with self.assertRaises(ValueError):
                self.model.transform(LATENCIES, k)

    def test_bad_row_width(self):
        with self.assertRaises(ValueError):
            self.model.transform([(1, 2, 3)], 1)
        with self.assertRaises(ValueError):
            self.model.inverse_transform([(1, 2, 3)])

    def test_mse_requires_equal_shapes(self):
        for other in ([(1,)], [(1, 2), (2, 3)]):
            with self.assertRaises(ValueError):
                mse([(1, 2)], other)

    def test_error_formula_and_monotonicity(self):
        rng = random.Random(42)
        rows = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(30)]
        model = PCA.fit(rows)
        last = math.inf
        for k in range(1, 7):
            error = mse(rows, model.inverse_transform(model.transform(rows, k)))
            self.assertLessEqual(error, last)
            self.assertAlmostEqual(
                error, 29 / (30 * 6) * sum(model.variances[k:]), places=11
            )
            last = error


class KernelTests(unittest.TestCase):
    def test_rbf_separates_rings(self):
        scores = rbf_scores(rings(), 0.5)
        a, b = scores[:12], scores[12:]
        self.assertTrue(max(a) < min(b) or max(b) < min(a))

    def test_kernel_centering_and_scaling(self):
        scores = rbf_scores(((0,), (1,)), 1)
        self.assertAlmostEqual(sum(row[0] for row in scores), 0)
        self.assertAlmostEqual(sum(row[0] ** 2 for row in scores), 1 - math.exp(-1))

    def test_no_positive_direction(self):
        with self.assertRaises(ValueError):
            rbf_scores([(1,), (1,)], 1)

    def test_invalid_gamma(self):
        for g in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                rbf_scores(rings(), g)
