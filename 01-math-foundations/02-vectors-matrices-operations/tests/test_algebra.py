"""Check arithmetic, shape rules and invertibility on small matrices."""

import math
import unittest
from dataclasses import FrozenInstanceError

from algebra import Matrix, Vector


class VectorTests(unittest.TestCase):
    def test_arithmetic(self) -> None:
        v, w = Vector([3, 4]), Vector([1, 2])
        self.assertEqual(v + w, Vector([4, 6]))
        self.assertEqual(v - w, Vector([2, 2]))
        self.assertEqual(2 * v, Vector([6, 8]))
        self.assertEqual(v.dot(w), 11)
        self.assertEqual(v.column().shape, (2, 1))

    def test_normalization(self) -> None:
        v = Vector([3, 4])
        self.assertEqual(v.magnitude(), 5)
        self.assertEqual(v.normalize(), Vector([0.6, 0.8]))
        with self.assertRaises(ValueError):
            Vector([0, 0]).normalize()

    def test_unequal_dimensions(self) -> None:
        v = Vector([1])
        for operation in (v.dot, v.__add__, v.__sub__):
            with self.assertRaises(ValueError):
                operation(Vector([2, 3]))

    def test_empty_and_nonfinite_inputs(self) -> None:
        for values in ([], [math.nan], [math.inf], [-math.inf]):
            with self.assertRaises(ValueError):
                Vector(values)


class MatrixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.a = Matrix([[1, 2], [3, 4]])
        self.b = Matrix([[5, 6], [7, 8]])

    def assertMatrixClose(self, actual: Matrix, expected: Matrix) -> None:
        self.assertEqual(actual.shape, expected.shape)
        for row, reference in zip(actual.data, expected.data, strict=True):
            for value, target in zip(row, reference, strict=True):
                self.assertAlmostEqual(value, target, delta=1e-9)

    def test_constructor_snapshots_rows(self) -> None:
        rows = [[1, 2], [3, 4]]
        copied = Matrix(rows)
        rows[0][0] = 99
        self.assertEqual(copied, self.a)
        with self.assertRaises(FrozenInstanceError):
            copied.data = ()

    def test_reject_malformed_rows(self) -> None:
        for rows in ([], [[]], [[1, 2], [3]], [[math.inf]], [[math.nan]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                Matrix(rows)

    def test_scalar_and_additive_operations(self) -> None:
        self.assertEqual(self.a + self.b, Matrix([[6, 8], [10, 12]]))
        self.assertEqual(self.a - self.b, Matrix([[-4, -4], [-4, -4]]))
        self.assertEqual(3 * self.a, Matrix([[3, 6], [9, 12]]))
        self.assertEqual(self.a * 0, Matrix.zeros(2, 2))

    def test_two_products_same_shape_different_entries(self) -> None:
        self.assertEqual(self.a * self.b, Matrix([[5, 12], [21, 32]]))
        self.assertEqual(self.a @ self.b, Matrix([[19, 22], [43, 50]]))
        self.assertNotEqual(self.a @ self.b, self.b @ self.a)

    def test_rectangular_transpose_and_product(self) -> None:
        m = Matrix([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(m.T.shape, (3, 2))
        self.assertEqual(m.T.T, m)
        self.assertEqual(m @ m.T, Matrix([[14, 32], [32, 77]]))
        self.assertEqual((self.a @ m).T, m.T @ self.a.T)

    def test_inner_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "Inner dimensions"):
            self.a @ Matrix([[1, 2]])

    def test_row_and_column_broadcast(self) -> None:
        row = Matrix([[10, 20]])
        col = row.T
        self.assertEqual(self.a + row, Matrix([[11, 22], [13, 24]]))
        self.assertEqual(self.a + col, Matrix([[11, 12], [23, 24]]))
        self.assertEqual(row + self.a, self.a + row)
        self.assertEqual(col - row, Matrix([[0, -10], [10, 0]]))
        self.assertEqual(col * row, Matrix([[100, 200], [200, 400]]))

    def test_nonbroadcastable_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "broadcast"):
            self.a + Matrix([[1, 2, 3]])

    def test_identity_on_both_sides(self) -> None:
        m = Matrix([[2, 4, 1], [0, 3, 7]])
        self.assertEqual(Matrix.identity(2) @ m, m)
        self.assertEqual(m @ Matrix.identity(3), m)
        with self.assertRaises(ValueError):
            Matrix.identity(0)

    def test_determinant_sign_and_size(self) -> None:
        self.assertEqual(self.a.determinant(), -2)
        self.assertEqual(Matrix(reversed(self.a.data)).determinant(), 2)
        self.assertEqual(Matrix([[4]]).inverse(), Matrix([[0.25]]))

    def test_three_invertible_pairs(self) -> None:
        for a in (self.a, Matrix([[4, 7], [2, 6]]), Matrix([[0, 1], [1, 0]])):
            inverse = a.inverse()
            self.assertMatrixClose(a @ inverse, Matrix.identity(2))
            self.assertMatrixClose(inverse @ a, Matrix.identity(2))

    def test_small_scale_alone_does_not_mean_singular(self) -> None:
        scaled = 1e-8 * Matrix.identity(2)
        self.assertMatrixClose(scaled.inverse() @ scaled, Matrix.identity(2))

    def test_adjugate_in_three_dimensions(self) -> None:
        m = Matrix([[1, 2, 0], [0, 1, 1], [2, 0, 1]])
        self.assertEqual(m.determinant(), 5)
        self.assertMatrixClose(m.inverse() @ m, Matrix.identity(3))

    def test_singular_matrices(self) -> None:
        for a in (Matrix([[0]]), Matrix([[1, 1], [2, 2]]), Matrix.zeros(3, 3)):
            self.assertEqual(a.determinant(), 0)
            with self.assertRaisesRegex(ValueError, "Singular"):
                a.inverse()

    def test_rectangular_matrix_has_no_square_inverse(self) -> None:
        m = Matrix([[1, 2, 3]])
        for operation in (m.inverse, m.determinant):
            with self.assertRaisesRegex(ValueError, "square"):
                operation()
