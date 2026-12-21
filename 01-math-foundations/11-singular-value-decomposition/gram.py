"""Independent full SVD route for small matrices, using symmetric Jacobi rotations."""

import math

from svd import (
    Factors,
    Matrix,
    Row,
    Rows,
    apply,
    basis,
    check_cutoff,
    multiply,
    scale_input,
    shape,
    transpose,
    unit,
)


def eigenpairs(gram: Rows) -> tuple[Row, Rows]:
    """Diagonalize G by explicit plane rotations. Return eigenvectors as rows."""
    n = len(gram)
    vectors = basis(n)
    if n == 1:
        return (gram[0][0],), vectors
    for _ in range(50 * n * n):
        # Select the largest off-diagonal coupling.
        b, i, j = max(
            (abs(gram[i][j]), i, j) for i in range(n) for j in range(i + 1, n)
        )
        if b <= 1e-14 * max(gram[t][t] for t in range(n)):
            break
        theta = math.atan2(2 * gram[i][j], gram[i][i] - gram[j][j]) / 2
        c, s = math.cos(theta), math.sin(theta)
        rotation = [list(row) for row in basis(n)]
        rotation[i][i], rotation[i][j] = c, -s
        rotation[j][i], rotation[j][j] = s, c
        gram = multiply(transpose(rotation), multiply(gram, rotation))
        vectors = multiply(vectors, rotation)
    else:
        raise ArithmeticError("Jacobi rotations did not converge.")
    order = sorted(range(n), key=lambda j: gram[j][j], reverse=True)
    columns = transpose(vectors)
    return tuple(gram[j][j] for j in order), tuple(columns[j] for j in order)


def gram_svd(a: Matrix, rtol: float = 1e-12) -> Factors:
    """A.T A gives the right directions. Resolve directions above the cutoff."""
    m, n = shape(a)
    check_cutoff(rtol)
    rtol = max(rtol, max(m, n) * math.ulp(1.0))
    x, scale = scale_input(a)
    values, axes = eigenpairs(multiply(transpose(x), x))
    left, sigmas, right = [], [], []
    for eigenvalue, v in zip(values, axes, strict=True):
        if len(sigmas) == min(m, n):
            break
        y = apply(x, v)
        # A spurious tiny positive eigenvalue can appear in a true null space.
        if math.hypot(*y) <= rtol * (sigmas[0] if sigmas else 0):
            continue
        sigma = math.sqrt(max(0.0, eigenvalue))
        if sigma <= rtol * (sigmas[0] if sigmas else 0):
            continue
        left.append(unit(y))
        sigmas.append(sigma)
        right.append(v)
    return Factors(m, n, tuple(left), tuple(v * scale for v in sigmas), tuple(right))
