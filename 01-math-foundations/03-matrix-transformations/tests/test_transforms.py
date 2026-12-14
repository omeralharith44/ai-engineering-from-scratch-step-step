"""Verify spatial invariants, composition order and invalid inputs."""

import math
import unittest
from itertools import combinations

from main import POINT, RESIZE, SQUARE, STEPS, TURN
from transforms import (
    apply,
    compose,
    determinant,
    multiply,
    reflect,
    rotation,
    scale,
    shear,
)


class GeometryTests(unittest.TestCase):
    def test_columns_are_images_of_basis_steps(self) -> None:
        matrix = ((4, 2), (1, 3))
        self.assertEqual(apply(matrix, (1, 0)), (4, 1))
        self.assertEqual(apply(matrix, (0, 1)), (2, 3))
        self.assertEqual(apply(matrix, POINT), (10, 5))

    def test_all_six_square_distances_survive_rotation(self) -> None:
        for p, q in combinations(SQUARE, 2):
            turn = rotation(45)
            self.assertAlmostEqual(
                math.dist(p, q), math.dist(apply(turn, p), apply(turn, q))
            )

    def test_quarter_turns_and_inverse(self) -> None:
        self.assertEqual(apply(TURN, POINT), (-1, 2))
        self.assertEqual(apply(rotation(-90), POINT), (1, -2))
        self.assertEqual(compose(TURN, TURN, TURN, TURN), scale(1, 1))
        self.assertEqual(compose(rotation(90), rotation(-90)), scale(1, 1))

    def test_halfway_around_a_quadrant(self) -> None:
        v = apply(rotation(45), (1, 0))
        for value in v:
            self.assertAlmostEqual(value, math.sqrt(0.5))

    def test_same_area_different_positions(self) -> None:
        first = compose(TURN, RESIZE)
        second = compose(RESIZE, TURN)
        self.assertEqual(determinant(first), 1)
        self.assertEqual(determinant(second), 1)
        self.assertEqual(apply(first, POINT), (-2, 1))
        self.assertEqual(apply(second, POINT), (-0.5, 4))
        self.assertNotEqual(first, second)

    def test_uniform_scale_commutes_with_rotation(self) -> None:
        uniform = scale(3, 3)
        self.assertEqual(compose(TURN, uniform), compose(uniform, TURN))

    def test_three_steps_at_eight_angles(self) -> None:
        matrix = compose(*STEPS)
        for angle in range(0, 360, 45):
            point = apply(rotation(angle), (1, 0))
            expected = point
            for step in STEPS:
                expected = apply(step, expected)
            self.assertLess(math.dist(apply(matrix, point), expected), 1e-12)
        self.assertAlmostEqual(determinant(matrix), math.prod(map(determinant, STEPS)))
        self.assertAlmostEqual(determinant(matrix), 1.2)

    def test_pure_shear_preserves_area_and_one_axis(self) -> None:
        self.assertEqual(apply(shear(1), (1, 0)), (1, 0))
        self.assertEqual(apply(shear(1), POINT), (3, 1))
        other = shear(-2, source="x", target="y")
        self.assertEqual(apply(other, POINT), (2, -3))
        self.assertEqual(determinant(other), 1)

    def test_reflection_flips_orientation_and_is_its_own_inverse(self) -> None:
        for axis, expected in (("x", (2, -1)), ("y", (-2, 1))):
            mirror = reflect(axis)
            self.assertEqual(apply(mirror, POINT), expected)
            self.assertEqual(determinant(mirror), -1)
            self.assertEqual(multiply(mirror, mirror), scale(1, 1))

    def test_collapse_loses_one_coordinate(self) -> None:
        flat = scale(2, 0)
        self.assertEqual(determinant(flat), 0)
        self.assertEqual(apply(flat, (2, 7)), apply(flat, (2, -4)))

    def test_three_right_handed_rotations(self) -> None:
        for axis, expected in (("x", (2, -3, 1)), ("y", (3, 1, -2)), ("z", (-1, 2, 3))):
            self.assertEqual(apply(rotation(90, axis=axis), (2, 1, 3)), expected)
            turn = rotation(33, axis=axis)
            self.assertAlmostEqual(determinant(turn), 1)
            self.assertAlmostEqual(math.hypot(*apply(turn, (2, 1, 3))), math.sqrt(14))

    def test_3d_shear_scale_and_mirror(self) -> None:
        point = (2, 1, 3)
        slide = shear(2, source="z", target="x", dim=3)
        self.assertEqual(apply(slide, point), (8, 1, 3))
        self.assertEqual(determinant(slide), 1)
        self.assertEqual(apply(scale(2, 3, 4), point), (4, 3, 12))
        self.assertEqual(determinant(scale(2, 3, 4)), 24)
        self.assertEqual(apply(reflect("xy"), point), (2, 1, -3))
        for plane in ("xy", "xz", "yz"):
            self.assertEqual(determinant(reflect(plane)), -1)

    def test_invalid_axes(self) -> None:
        with self.assertRaises(ValueError):
            rotation(10, axis="w")
        with self.assertRaises(ValueError):
            shear(1, target="x", source="x")
        with self.assertRaises(ValueError):
            shear(1, target="z")
        with self.assertRaises(ValueError):
            reflect("xyz")

    def test_shape_mismatch(self) -> None:
        for bad in ((), ((1, 2), (3,)), ((1,),)):
            with self.assertRaises(ValueError):
                determinant(bad)
        with self.assertRaises(ValueError):
            apply(TURN, (1, 2, 3))
        with self.assertRaises(ValueError):
            compose(TURN, rotation(45, axis="z"))
        with self.assertRaises(ValueError):
            scale(1)

    def test_nonfinite_inputs(self) -> None:
        for invalid in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                apply(TURN, (1, invalid))
            with self.assertRaises(ValueError):
                determinant(((1, invalid), (0, 1)))
            with self.assertRaises(ValueError):
                rotation(invalid)
            with self.assertRaises(ValueError):
                scale(invalid, 2)
