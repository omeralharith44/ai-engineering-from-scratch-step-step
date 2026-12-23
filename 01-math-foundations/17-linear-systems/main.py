"""Separate fixed cost from item cost in a toy inference endpoint."""

import math

from fitting import (
    condition_2x2,
    conjugate_gradient,
    least_squares,
    minimum_norm_row,
    normal,
)
from systems import (
    Vector,
    apply,
    cholesky,
    classify,
    dot,
    factor_lu,
    gaussian,
    residual,
    solve_spd,
    transpose,
)

BATCH = [[1, 1], [1, 3]]
TIMES = [8, 14]
DESIGN = [[1, k] for k in range(1, 5)]
OBSERVED = [8, 12, 14, 17]


def rounded(values: Vector) -> list[float]:
    return [round(x, 5) + 0.0 for x in values]


def exact_demo() -> None:
    x = gaussian(BATCH, TIMES)
    print(
        f"Batch | setup={x[0]:g} ms  item={x[1]:g} ms  five items={dot([1,5],x):g} ms"
    )
    factors = factor_lu(BATCH)
    for target in (TIMES, [7, 15]):
        print(f"Reuse LU | times={target}  costs={rounded(factors.solve(target))}")
    for a, b in (
        (BATCH, TIMES),
        ([[1, 1], [1, 1]], [8, 8]),
        ([[1, 1], [1, 1]], [8, 9]),
        (DESIGN, OBSERVED),
    ):
        rank, augmented, kind = classify(a, b)
        print(f"Exact | {len(a)} rows  ranks=({rank}, {augmented})  {kind}")
    print(
        f"One observation | minimum norm={minimum_norm_row([1,1],8)[0]:g} ms per component"
    )


def fit_demo() -> None:
    weights = least_squares(DESIGN, OBSERVED)
    errors = residual(DESIGN, weights, OBSERVED)
    print(
        f"QR | costs={rounded(weights)}  predictions={rounded(apply(DESIGN,weights))}"
    )
    print(
        f"Residual | b - Ax={rounded(errors)}  SSE={dot(errors,errors):.3f}  A^T r={rounded(apply(transpose(DESIGN),errors))}"
    )
    print(f"Normal | costs={rounded(normal(DESIGN,OBSERVED))}")
    print(f"Course data | costs={rounded(least_squares(DESIGN,[3,5,6,8]))}")
    spd = [[4, 2], [2, 5]]
    b = [8, 12]
    lower = cholesky(spd)
    print(f"Cholesky | L={lower}  x={rounded(solve_spd(spd,b))}")
    for cap in (1, 2):
        result = conjugate_gradient(lambda v: apply(spd, v), b, budget=cap)
        print(
            f"CG | steps={result.steps}  norm={result.residual_norm:.3g}  converged={result.converged}  x={rounded(result.x)}"
        )


def sensitivity_demo() -> None:
    a = [[1, 1], [1, 1.01]]
    print(f"Sensitivity | condition={condition_2x2(a):.3f}")
    for t in (8.03, 8.04):
        b = [8, t]
        x = gaussian(a, b)
        ridge = normal(a, b, 0.01)
        print(
            f"Total={t:.2f}  exact={rounded(x)}  ridge={rounded(ridge)}  ridge residual={math.hypot(*residual(a,ridge,b)):.5f}"
        )


if __name__ == "__main__":
    exact_demo()
    fit_demo()
    sensitivity_demo()
