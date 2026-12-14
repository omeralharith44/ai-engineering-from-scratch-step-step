"""Track one keypoint, then find the lines a linear map preserves."""

import argparse
import math

from spectrum import diagonalize, eigenvalues, real_pairs
from transforms import (
    Matrix,
    Vector,
    apply,
    compose,
    determinant,
    multiply,
    reflect,
    rotation,
    scale,
    shear,
)

POINT = (2, 1)
SQUARE = ((0, 0), (1, 0), (1, 1), (0, 1))
MIX = ((2, 1), (1, 2))
PREVIOUS_WEIGHTS = ((1, 1), (2, -1))
ASYMMETRIC = ((4, 2), (1, 3))
TURN = rotation(90)
RESIZE = scale(2, 0.5)
STEPS = (rotation(30), scale(1.5, 0.8), shear(0.3))


def show(point: Vector) -> str:
    rounded = (round(x, 5) or 0.0 for x in point)
    return "(" + ", ".join(f"{x:g}" for x in rounded) + ")"


def repeat(matrix: Matrix, point: Vector, steps: int) -> Vector:
    if steps < 0:
        raise ValueError("Steps must be nonnegative")
    for _ in range(steps):
        point = apply(matrix, point)
    return point


def trace_geometry() -> None:
    print("Unit square | origin, right, opposite, top")
    for name, matrix in (
        ("Rotate 45", rotation(45)),
        ("Scale", RESIZE),
        ("Shear", shear(1)),
        ("Reflect y", reflect("y")),
    ):
        corners = " ".join(show(apply(matrix, p)) for p in SQUARE)
        print(f"{name} | det={determinant(matrix):g} | {corners}")
    point = (2, 1, 3)
    for axis in "xyz":
        turn = rotation(90, axis=axis)
        print(
            f"3D around {axis} | {show(point)} -> {show(apply(turn, point))} | det={determinant(turn):g}"
        )

    combined = compose(*STEPS)
    print("Unit circle | rotate 30, scale (1.5, 0.8), shear x by 0.3")
    for degrees in range(0, 360, 45):
        source = apply(rotation(degrees), (1, 0))
        print(f"{degrees:3} deg | {show(source)} -> {show(apply(combined, source))}")
    product = math.prod(determinant(step) for step in STEPS)
    print(f"Combined det={determinant(combined):g} | product={product:g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="Also trace the square, 3D axes and circle",
    )
    args = parser.parse_args()
    print(f"Keypoint {show(POINT)} | centered coordinates")
    for name, matrix in (
        ("Rotate then scale", compose(TURN, RESIZE)),
        ("Scale then rotate", compose(RESIZE, TURN)),
    ):
        print(f"{name} -> {show(apply(matrix, POINT))} | det={determinant(matrix):g}")

    print("Mixing matrix | rows (2, 1), (1, 2)")
    for vector in (POINT, (1, 1), (1, -1)):
        print(f"{show(vector)} -> {show(apply(MIX, vector))}")

    for value, unit in real_pairs(MIX):
        actual = apply(MIX, unit)
        expected = tuple(value * x for x in unit)
        print(
            f"lambda={value:g} | unit={show(unit)} | residual={math.dist(actual, expected):.2e}"
        )
    basis, diagonal, inverse = diagonalize(MIX)
    recovered = multiply(multiply(basis, diagonal), inverse)
    print("Rebuilt rows = " + ", ".join(map(show, recovered)))
    print(f"After 3 passes | {show(POINT)} -> {show(repeat(MIX, POINT, 3))}")
    print(f"Extra example | eigenvalues={eigenvalues(ASYMMETRIC)}")
    print(
        f"Quarter turn | eigenvalues={eigenvalues(TURN)} | real directions={len(real_pairs(TURN))}"
    )

    window = (3, 4)
    first = apply(PREVIOUS_WEIGHTS, window)
    second = apply(PREVIOUS_WEIGHTS, first)
    roots = eigenvalues(PREVIOUS_WEIGHTS)
    print(f"Lesson 02 weights only | {show(window)} -> {show(first)} -> {show(second)}")
    print(f"Weight eigenvalues = {roots[0]:.5f}, {roots[1]:.5f}")
    if args.geometry:
        trace_geometry()


if __name__ == "__main__":
    main()
