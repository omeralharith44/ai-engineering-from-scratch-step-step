"""Verify eigenpair equations, basis completeness and exceptional cases."""

import math
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO

from compare import check_numpy
from main import ASYMMETRIC, MIX, POINT, PREVIOUS_WEIGHTS, TURN, repeat
from spectrum import diagonalize, eigenvalues, real_pairs
from transforms import (
    Matrix,
    apply,
    determinant,
    multiply,
    reflect,
    rotation,
    scale,
    shear,
)


class SpectrumTests(unittest.TestCase):
    def assertRebuilds(self, matrix: Matrix) -> None:
        basis, diagonal, inverse = diagonalize(matrix)
        result = multiply(multiply(basis, diagonal), inverse)
        for row, original in zip(result, matrix, strict=True):
            self.assertLess(math.dist(row, original), 1e-12)

    def test_two_diagonal_lines(self) -> None:
        self.assertEqual(eigenvalues(MIX), (3, 1))
        self.assertEqual(apply(MIX, (1, 1)), (3, 3))
        self.assertEqual(apply(MIX, (1, -1)), (1, -1))
        self.assertEqual(apply(MIX, POINT), (5, 4))
        self.assertRebuilds(MIX)

    def test_trace_product_and_asymmetric_directions(self) -> None:
        roots = eigenvalues(ASYMMETRIC)
        self.assertEqual(roots, (5, 2))
        self.assertEqual(sum(roots), 7)
        self.assertEqual(math.prod(roots), determinant(ASYMMETRIC))
        self.assertEqual(apply(ASYMMETRIC, (2, 1)), (10, 5))
        self.assertEqual(apply(ASYMMETRIC, (1, -1)), (2, -2))
        self.assertRebuilds(ASYMMETRIC)

    def test_real_vectors_are_unit_length_and_satisfy_equation(self) -> None:
        for matrix in (
            MIX,
            ASYMMETRIC,
            PREVIOUS_WEIGHTS,
            reflect("y"),
            scale(1, 4),
            ((3, 0), (7, 2)),
        ):
            for value, v in real_pairs(matrix):
                expected = tuple(value * x for x in v)
                self.assertAlmostEqual(math.hypot(*v), 1)
                self.assertLess(math.dist(apply(matrix, v), expected), 1e-12)

    def test_negative_value_reverses_direction(self) -> None:
        mirror = reflect("y")
        self.assertEqual(eigenvalues(mirror), (1, -1))
        self.assertEqual(apply(mirror, (2, 0)), (-2, 0))

    def test_quarter_turn_has_no_real_eigenline(self) -> None:
        self.assertEqual(eigenvalues(TURN), (1j, -1j))
        self.assertEqual(real_pairs(TURN), ())
        with self.assertRaisesRegex(ValueError, "independent real"):
            diagonalize(TURN)

    def test_complex_pair_can_include_scaling(self) -> None:
        self.assertEqual(eigenvalues(((2, -3), (3, 2))), (2 + 3j, 2 - 3j))

    def test_repeated_eigenvalue_with_full_basis(self) -> None:
        for matrix in (scale(0, 0), scale(3, 3), rotation(180)):
            self.assertEqual(len(real_pairs(matrix)), 2)
            self.assertRebuilds(matrix)

    def test_shear_has_one_independent_direction(self) -> None:
        matrix = shear(1)
        self.assertEqual(eigenvalues(matrix), (1, 1))
        self.assertEqual(real_pairs(matrix), ((1, (1, 0)),))
        self.assertEqual(repeat(matrix, (0, 1), 5), (5, 1))
        with self.assertRaisesRegex(ValueError, "independent real"):
            diagonalize(matrix)

    def test_singular_matrix_can_still_be_diagonalizable(self) -> None:
        matrix = ((1, 2), (2, 4))
        self.assertEqual(eigenvalues(matrix), (5, 0))
        self.assertEqual(apply(matrix, (-2, 1)), (0, 0))
        self.assertRebuilds(matrix)

    def test_previous_weights_square_to_three_times_identity(self) -> None:
        positive, negative = eigenvalues(PREVIOUS_WEIGHTS)
        self.assertAlmostEqual(positive, math.sqrt(3))
        self.assertAlmostEqual(negative, -math.sqrt(3))
        self.assertEqual(multiply(PREVIOUS_WEIGHTS, PREVIOUS_WEIGHTS), scale(3, 3))
        self.assertEqual(repeat(PREVIOUS_WEIGHTS, (3, 4), 2), (9, 12))
        self.assertRebuilds(PREVIOUS_WEIGHTS)

    def test_three_steps_from_eigen_coordinates(self) -> None:
        self.assertEqual(repeat(MIX, POINT, 0), POINT)
        self.assertEqual(repeat(MIX, POINT, 3), (41, 40))
        basis, _, inverse = diagonalize(MIX)
        coords = apply(inverse, POINT)
        prediction = apply(basis, (3**3 * coords[0], coords[1]))
        self.assertLess(math.dist(prediction, (41, 40)), 1e-12)
        with self.assertRaises(ValueError):
            repeat(MIX, POINT, -1)

    def test_large_and_small_scales(self) -> None:
        for factor in (1e-180, 1e180):
            big, small = eigenvalues(scale(2 * factor, factor))
            self.assertAlmostEqual(big / factor, 2)
            self.assertAlmostEqual(small / factor, 1)
        self.assertEqual(eigenvalues(scale(1e16, 1)), (1e16, 1))

    def test_eigenanalysis_checks_dimension(self) -> None:
        for matrix in ((), scale(1, 2, 3), ((1, 2), (3,)), ((math.inf, 0), (0, 1))):
            with self.assertRaises(ValueError):
                eigenvalues(matrix)

    @unittest.skipUnless(find_spec("numpy"), "NumPy comparison is optional")
    def test_numeric_library_agreement(self) -> None:
        with redirect_stdout(StringIO()):
            check_numpy()
