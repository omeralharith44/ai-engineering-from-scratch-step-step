"""Independent NumPy checks for the geometry and the 2D eigensolver."""

import math

from main import ASYMMETRIC, MIX, PREVIOUS_WEIGHTS, STEPS, TURN
from spectrum import diagonalize, eigenvalues, real_pairs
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


def check_numpy() -> None:
    import numpy as np

    close = np.testing.assert_allclose
    for axis in "xyz":
        r = np.asarray(rotation(37, axis=axis))
        close(r.T @ r, np.eye(3), atol=1e-12)
        close(np.linalg.det(r), 1)
        close(apply(rotation(37, axis=axis), (2, 1, 3)), r @ [2, 1, 3])

    combined = compose(*STEPS)
    theta = np.deg2rad(30)
    c, s = np.cos(theta), np.sin(theta)
    reference = np.array([[1, 0.3], [0, 1]]) @ np.diag([1.5, 0.8]) @ [[c, -s], [s, c]]
    close(combined, reference, atol=1e-12)
    close(determinant(combined), np.linalg.det(reference))
    angles = np.arange(8) * np.pi / 4
    points = np.column_stack((np.cos(angles), np.sin(angles)))
    close(
        [apply(combined, tuple(row)) for row in points],
        points @ reference.T,
        atol=1e-12,
    )

    cases = (
        MIX,
        ASYMMETRIC,
        PREVIOUS_WEIGHTS,
        TURN,
        ((3, 1), (0, 2)),
        reflect("y"),
        shear(1),
        scale(2, 2),
        scale(0, 3),
        combined,
    )
    for matrix in cases:
        a = np.asarray(matrix, dtype=float)
        values, vectors = np.linalg.eig(a)
        close(np.sort_complex(eigenvalues(matrix)), np.sort_complex(values), atol=1e-12)
        close(a @ vectors, vectors * values, atol=1e-12)
        pairs = real_pairs(matrix)
        for value, v in pairs:
            close(a @ v, value * np.asarray(v), atol=1e-12)
            close(np.linalg.norm(v), 1)
        if len(pairs) == 2:
            basis, diagonal, inverse = diagonalize(matrix)
            close(multiply(multiply(basis, diagonal), inverse), a, atol=1e-12)
            close(inverse, np.linalg.inv(basis), atol=1e-12)

    values, vectors = np.linalg.eigh(np.array(MIX, dtype=float))
    close(values, [1, 3])
    # A sign flip of an eigenvector represents the same line.
    first_direction = real_pairs(MIX)[0][1]
    close(abs(vectors[:, -1] @ first_direction), 1)
    share = values[-1] / math.fsum(values)
    print(
        f"NumPy {np.__version__} | three rotation axes, eight points and {len(cases)} spectra passed"
    )
    print(f"Symmetric example as covariance | largest variance share = {share:.0%}")


if __name__ == "__main__":
    check_numpy()
