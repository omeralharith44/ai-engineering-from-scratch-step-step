"""Time factorization plus one solve. Do not include list conversions or validation of results."""

import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from systems import factor_lu, solve_spd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent / "outputs"
SIZES = (10, 50, 200, 500)


def run() -> None:
    rng = np.random.default_rng(517)
    lines = []
    with threadpool_limits(limits=1, user_api="blas"):
        np.linalg.solve(np.eye(2), np.ones(2))
        for n in SIZES:
            design = rng.standard_normal((n, n))
            a = design @ design.T + n * np.eye(n)
            b = rng.standard_normal(n)
            matrix, rhs = a.tolist(), b.tolist()
            solvers = {
                "LU": lambda: factor_lu(matrix).solve(rhs),
                "Cholesky": lambda: solve_spd(matrix, rhs),
                "NumPy": lambda: np.linalg.solve(a, b),
            }
            for name, solve in solvers.items():
                times = []
                errors = []
                for _ in range(3):
                    start = perf_counter()
                    x = solve()
                    times.append(1000 * (perf_counter() - start))
                    errors.append(float(np.linalg.norm(a @ x - b) / np.linalg.norm(b)))
                if not max(errors) < 1e-10:
                    raise ArithmeticError("Large relative residual.")
                lines.append(
                    (
                        n,
                        name,
                        f"{min(times):.6f}",
                        f"{median(times):.6f}",
                        f"{max(errors):.3e}",
                    )
                )
                print(*lines[-1], flush=True)
    OUT.mkdir(exist_ok=True)
    with (OUT / "timings.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["size", "solver", "best_ms", "median_ms", "max_relative_residual"]
        )
        writer.writerows(lines)


if __name__ == "__main__":
    run()
