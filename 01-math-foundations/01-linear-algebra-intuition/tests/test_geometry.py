"""Check geometric identities, shape contracts and numerical edge cases."""

import math
import random
import unittest
from itertools import combinations

from geometry import (
    add,
    angle_degrees,
    cosine,
    dot,
    gram_schmidt,
    independent,
    magnitude,
    matmul,
    matvec,
    project,
    rank,
    scale,
    subtract,
    transpose,
    unit,
)
from main import EXPAND, FEATURES, QUERY, ROTATE, WEIGHTS


class VectorTests(unittest.TestCase):
    def test_coordinate_arithmetic(self) -> None:
        self.assertEqual(add((3, 4), (1, -2)), (4, 2))
        self.assertEqual(subtract((3, 4), (1, -2)), (2, 6))
        self.assertEqual(scale((3, 4), -2), (-6, -8))

    def test_length_and_direction(self) -> None:
        self.assertEqual(dot(QUERY, QUERY), 25)
        self.assertEqual(magnitude(QUERY), 5)
        self.assertEqual(unit(QUERY), (0.6, 0.8))
        self.assertAlmostEqual(magnitude(unit(QUERY)), 1)

    def test_no_silent_truncation(self) -> None:
        for operation in (add, subtract, dot, cosine, project):
            with self.subTest(operation=operation.__name__), self.assertRaises(
                ValueError
            ):
                operation((1, 2, 3), (1, 2))

    def test_empty_and_nonfinite_coordinates(self) -> None:
        for bad in ((), (math.nan,), (math.inf,), (-math.inf,)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                magnitude(bad)
            with self.assertRaises(ValueError):
                dot(bad, bad)

    def test_zero_can_be_measured_but_has_no_direction(self) -> None:
        zero = (0, 0)
        self.assertEqual(magnitude(zero), 0)
        self.assertEqual(dot(zero, QUERY), 0)
        self.assertEqual(project(zero, QUERY), zero)
        for operation in (
            unit,
            lambda v: cosine(v, QUERY),
            lambda v: project(QUERY, v),
        ):
            with self.assertRaisesRegex(ValueError, "no direction"):
                operation(zero)

    def test_extreme_scales_keep_direction(self) -> None:
        for value in (5e-324, 1e-200, 1e200, 1.7e308):
            direction = unit((value, value))
            self.assertAlmostEqual(direction[0], 1 / math.sqrt(2))
            self.assertAlmostEqual(magnitude(direction), 1)
        with self.assertRaises(ValueError):
            magnitude((1.7e308, 1.7e308))

    def test_angles_in_degrees(self) -> None:
        for b, degrees in [((2, 0), 0), ((1, 1), 45), ((0, 3), 90), ((-1, 0), 180)]:
            self.assertAlmostEqual(angle_degrees((1, 0), b), degrees)
        self.assertAlmostEqual(angle_degrees(QUERY, (10, 0)), 53.13010235)

    def test_diagonal_projection_and_reconstruction(self) -> None:
        b = (1, 1)
        p = project(QUERY, b)
        r = subtract(QUERY, p)
        for coordinate in p:
            self.assertAlmostEqual(coordinate, 3.5)
        self.assertAlmostEqual(dot(r, b), 0)
        self.assertEqual(add(p, r), QUERY)
        self.assertAlmostEqual(dot(p, p) + dot(r, r), dot(QUERY, QUERY))

    def test_projection_depends_on_line_not_direction_sign_or_scale(self) -> None:
        for b in ((10, 0), (2, 0), (-2, 0), (1e-200, 0)):
            self.assertEqual(project(QUERY, b), (3, 0))
        self.assertAlmostEqual(cosine(QUERY, (-2, 0)), -0.6)

    def test_projection_in_three_dimensions(self) -> None:
        point, axis = (1, 2, 3), (1, 1, 1)
        p = project(point, axis)
        for value in p:
            self.assertAlmostEqual(value, 2)
        self.assertAlmostEqual(dot(subtract(point, p), axis), 0)


class MatrixTests(unittest.TestCase):
    def test_rectangular_transpose(self) -> None:
        self.assertEqual(transpose(EXPAND), ((1, 0, 1), (0, 1, 1)))
        self.assertEqual(transpose(transpose(EXPAND)), EXPAND)

    def test_composition_with_nonsquare_factors(self) -> None:
        combined = matmul(WEIGHTS, EXPAND)
        self.assertEqual(combined, ((1, 1), (1, -1)))
        self.assertEqual(matvec(combined, QUERY), (7, -1))
        self.assertEqual(matvec(WEIGHTS, matvec(EXPAND, QUERY)), (7, -1))

    def test_rotation_preserves_length_and_turns_counterclockwise(self) -> None:
        turned = matvec(ROTATE, QUERY)
        self.assertEqual(turned, (-4, 3))
        self.assertEqual(magnitude(turned), 5)
        self.assertEqual(dot(turned, QUERY), 0)

    def test_scaling_and_rotation_do_not_commute(self) -> None:
        stretch = ((2, 0), (0, 3))
        self.assertEqual(matvec(stretch, (1, 1)), (2, 3))
        self.assertNotEqual(matmul(stretch, ROTATE), matmul(ROTATE, stretch))

    def test_reject_empty_ragged_or_nonfinite_rows(self) -> None:
        for rows in ((), ((),), ((1, 2), (3,)), ((1, math.nan),)):
            for operation in (rank, transpose):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    operation(rows)

    def test_reject_wrong_inner_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            matvec(WEIGHTS, QUERY)
        with self.assertRaises(ValueError):
            matmul(EXPAND, EXPAND)

    def test_rank_and_independence(self) -> None:
        self.assertEqual(rank(FEATURES), 2)
        self.assertEqual(rank(transpose(FEATURES)), 2)
        self.assertFalse(independent(FEATURES))
        self.assertTrue(independent(FEATURES[:2]))
        self.assertTrue(independent(()))
        self.assertEqual(rank(((0, 0), (0, 0))), 0)

    def test_pivot_swap_and_skipped_column(self) -> None:
        self.assertEqual(rank(((0, 0, 2), (0, 1, 1))), 2)
        self.assertEqual(rank(((0,), (2,), (0,))), 1)

    def test_numerical_rank_uses_relative_tolerance(self) -> None:
        for size in (1e-150, 1.0, 1e150):
            self.assertEqual(rank(((size, 0), (0, size))), 2)
            self.assertEqual(rank(((size, 0), (0, size * 1e-12))), 1)

    def test_gram_schmidt_drops_redundant_directions(self) -> None:
        self.assertEqual(
            gram_schmidt(((0, 0), (10, 0), QUERY, (13, 4))), ((1, 0), (0, 1))
        )
        self.assertEqual(gram_schmidt(((0, 0),)), ())
        with self.assertRaises(ValueError):
            gram_schmidt(((0, 0), (1,)))

    def test_all_basis_pairs_and_lengths(self) -> None:
        vectors = ((1, 1, 0), (1, 0, 1), (0, 1, 1))
        basis = gram_schmidt(iter(vectors))
        self.assertEqual(len(basis), 3)
        for u in basis:
            self.assertAlmostEqual(magnitude(u), 1)
        for u, v in combinations(basis, 2):
            self.assertAlmostEqual(dot(u, v), 0)

    def test_five_synthetic_vectors_have_ten_pairs(self) -> None:
        rng = random.Random(42)
        vectors = [tuple(rng.uniform(-1, 1) for _ in range(50)) for _ in range(5)]
        pairs = list(combinations(range(5), 2))
        self.assertEqual(len(pairs), 10)
        best = max(pairs, key=lambda pair: cosine(vectors[pair[0]], vectors[pair[1]]))
        # On the unit sphere the closest pair must also have the highest cosine.
        normalized = list(map(unit, vectors))
        closest = min(
            pairs, key=lambda pair: math.dist(normalized[pair[0]], normalized[pair[1]])
        )
        self.assertEqual(best, closest)
