"""Trace the two components of a latency table, then fit a line with SVD."""

import math
from statistics import fmean

from gram import gram_svd
from svd import Matrix, Rows, apply, multiply, power_svd, transpose

LATENCY = ((6, 8), (8, 6), (12, 14), (14, 12))
DESIGN = ((1, 1), (2, 1), (3, 1))
OBSERVED = (3, 5, 6)


def center(a: Matrix) -> tuple[tuple[float, ...], Rows]:
    mean = tuple(map(fmean, transpose(a)))
    return mean, tuple(
        tuple(x - m for x, m in zip(row, mean, strict=True)) for row in a
    )


def error(a: Matrix, b: Matrix) -> float:
    return math.sqrt(
        math.fsum(
            (x - y) ** 2
            for row, other in zip(a, b, strict=True)
            for x, y in zip(row, other, strict=True)
        )
    )


def show_latency() -> None:
    mean, a = center(LATENCY)
    svd = power_svd(a)
    print("Centered latency table | 4 x 2")
    print("Mean:", mean)
    print("Gram matrix:", multiply(transpose(a), a))
    for i, (s, v) in enumerate(zip(svd.values, svd.right, strict=True), start=1):
        print(
            f"Axis {i}: sigma={s:.6f}  sample variance={s*s/(len(a)-1):.6f}  cumulative energy={svd.retained(i):.2%}"
        )
    print("Rank 1 with training mean restored")
    for row in svd.reconstruct(1):
        print(tuple(round(x + m, 6) for x, m in zip(row, mean, strict=True)))
    for k in range(svd.rank + 1):
        gap = error(a, svd.reconstruct(k))
        print(
            f"k={k}  Frobenius error={gap:.6f}  MSE={gap**2/8:.6f}  factor entries={k*(svd.m+svd.n+1)}"
        )
    u, sigma, vt = gram_svd(a).full()
    print(
        f"Full Gram reconstruction error={error(a,multiply(multiply(u,sigma),vt)):.2e}"
    )


def show_solve() -> None:
    result = power_svd(DESIGN)
    slope, intercept = result.solve(OBSERVED)
    predicted = apply(DESIGN, (slope, intercept))
    residual = tuple(p - t for p, t in zip(predicted, OBSERVED, strict=True))
    print("\nThree measurements, two unknowns")
    print(f"Slope={slope:.6f}  intercept={intercept:.6f}")
    print("Fit:", tuple(round(x, 6) for x in predicted))
    print("Residual:", tuple(round(x, 6) for x in residual))
    print(f"Sum of squared errors={math.fsum(x*x for x in residual):.6f}")
    short = power_svd(((1, 1),)).solve((6,))
    print("Minimum-norm solution to x + y = 6:", tuple(round(x, 6) for x in short))


def show_stability() -> None:
    print("\nSensitivity | singular values 1000, 1 and 0.001")
    a = ((1000, 0, 0), (0, 1, 0), (0, 0, 0.001))
    result = power_svd(a)
    condition = result.values[0] / result.values[-1]
    print(f"Condition of A={condition:.0e}  condition of Gram={condition**2:.0e}")
    print(f"Last coordinate from target 0.002: {result.solve((0,0,0.002))[-1]:.6f}")
    print(f"Last coordinate with rtol=1e-5: {result.solve((0,0,0.002),1e-5)[-1]:.6f}")


if __name__ == "__main__":
    show_latency()
    show_solve()
    show_stability()
