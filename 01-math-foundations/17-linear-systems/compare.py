"""Numerical experiments with independent library implementations on CPU."""

import numpy as np
from fitting import (
    condition_2x2,
    conjugate_gradient,
    least_squares,
    minimum_norm_row,
    normal,
    qr,
)
from main import DESIGN, OBSERVED
from numpy.testing import assert_allclose
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import diags
from scipy.sparse.linalg import cg
from sklearn.linear_model import LinearRegression, Ridge
from systems import apply, cholesky, factor_lu, gaussian, solve_spd
from threadpoolctl import threadpool_limits


def compare_direct() -> None:
    a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]], dtype=float)
    b = np.array([6, 15, 27])
    expected = np.linalg.solve(a, b)
    assert_allclose(gaussian(a, b), expected, atol=1e-12)
    factors = factor_lu(a)
    reference = lu_factor(a)
    for target in (b, *np.eye(3)):
        assert_allclose(factors.solve(target), lu_solve(reference, target), atol=1e-12)
    print(f"Pivoted 3x3 | x={expected.round(5).tolist()}  reused LU for 4 targets")
    rng = np.random.default_rng(170)
    for n in range(1, 11):
        for _ in range(10):
            z = rng.normal(size=(n, n))
            a = z @ z.T + n * np.eye(n)
            b = rng.normal(size=n)
            expected = np.linalg.solve(a, b)
            for result in (
                gaussian(a, b),
                factor_lu(a).solve(b),
                solve_spd(a, b),
                least_squares(a, b),
            ):
                assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
            lower = cholesky(a)
            assert_allclose(lower, np.linalg.cholesky(a), atol=1e-12)
            assert_allclose(
                2 * np.log(np.diag(lower)).sum(), np.linalg.slogdet(a)[1], atol=1e-12
            )
    print("100 SPD systems | Gaussian, LU, Cholesky, QR and log determinant verified")


def compare_fit() -> None:
    a = np.array(DESIGN, dtype=float)
    b = np.array([3, 5, 6, 8], dtype=float)
    coeff = np.linalg.lstsq(a, b, rcond=None)[0]
    assert_allclose(coeff, least_squares(a, b))
    assert_allclose(coeff, normal(a, b))
    print(
        f"Course check | A^T b={(a.T@b).tolist()}  coefficients={coeff.round(5).tolist()}"
    )
    data = np.array(OBSERVED, dtype=float)
    assert_allclose(
        least_squares(a, data), LinearRegression(fit_intercept=False).fit(a, data).coef_
    )
    rng = np.random.default_rng(17)
    x = rng.normal(size=(50, 5))
    y = x @ np.array([1.0, 3.0, -2.0, 0.5, -1.0]) + rng.normal(scale=0.1, size=50)
    baseline = np.linalg.lstsq(x, y, rcond=None)[0]
    q, r = np.linalg.qr(x, mode="reduced")
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    ours_q, ours_r = qr(x)
    assert_allclose(np.array(ours_q) @ ours_r, x, atol=1e-12)
    assert_allclose(np.array(ours_q).T @ ours_q, np.eye(5), atol=1e-12)
    solutions = [
        normal(x, y),
        least_squares(x, y),
        np.linalg.solve(r, q.T @ y),
        vt.T @ ((u.T @ y) / s),
        LinearRegression(fit_intercept=False).fit(x, y).coef_,
    ]
    for solution in solutions:
        assert_allclose(solution, baseline, atol=1e-12, rtol=1e-12)
    error = max(np.max(np.abs(t - baseline)) for t in solutions)
    print(f"50x5 | normal, QR, SVD, lstsq and sklearn  max gap={error:.2e}")
    print(f"Condition | A={np.linalg.cond(x):.5f}  A^T A={np.linalg.cond(x.T@x):.5f}")
    for lam in (0.01, 0.1, 1.0, 10.0):
        for design, target in ((x, y), (a, data)):
            model = Ridge(alpha=lam, fit_intercept=False, solver="svd")
            assert_allclose(
                normal(design, target, lam), model.fit(design, target).coef_, atol=1e-12
            )
    print("Ridge | 8 sklearn checks with matching intercept policy")
    for mat, target in (
        ([[1, 1]], [8]),
        ([[1, 1], [2, 2]], [8, 16]),
        ([[1, 1], [1, 1]], [8, 9]),
    ):
        best = np.linalg.pinv(mat) @ target
        assert_allclose(best, np.linalg.lstsq(mat, target, rcond=None)[0])
        assert_allclose(best, minimum_norm_row([1, 1], 8.5 if target == [8, 9] else 8))
    print(f"Pseudoinverse | inconsistent duplicate rows  x={best.round(4).tolist()}")


def sensitivity() -> None:
    a = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-10]])
    cond = np.linalg.cond(a)
    assert_allclose(condition_2x2(a), cond, rtol=1e-5)
    reg = np.linalg.cond(a.T @ a + 0.01 * np.eye(2))
    print(
        f"Nearly parallel | condition(A)={cond:.3e}  condition(regularized Gram)={reg:.2f}"
    )
    for t in (8.0000000003, 8.0000010003):
        b = np.array([8.0, t])
        direct = np.asarray(gaussian(a, b))
        ridge = np.asarray(normal(a, b, 0.01))
        assert_allclose(direct, np.linalg.solve(a, b), atol=1e-9)
        assert_allclose(
            ridge, Ridge(alpha=0.01, fit_intercept=False, solver="svd").fit(a, b).coef_
        )
        print(
            f"Total={t:.10f}  norm(x)={np.linalg.norm(direct):.3f}  residual={np.linalg.norm(b-a@direct):.3e}  ridge norm={np.linalg.norm(ridge):.3f}  ridge residual={np.linalg.norm(b-a@ridge):.3e}"
        )


def iterations() -> None:
    rng = np.random.default_rng(71)
    n = 100
    z = rng.normal(size=(n, n))
    spd = z @ z.T + n * np.eye(n)
    rhs = rng.normal(size=n)
    dense = spd.tolist()
    result = conjugate_gradient(lambda v: apply(dense, v), rhs, budget=n)
    assert result.converged
    assert_allclose(result.x, np.linalg.solve(spd, rhs), atol=1e-9)
    print(
        f"CG dense | n=100  steps={result.steps}  residual={result.residual_norm:.3e}"
    )
    n = 1000
    sparse = diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    rhs = rng.normal(size=n)
    result = conjugate_gradient(lambda v: sparse @ v, rhs)
    check, info = cg(sparse, rhs, rtol=0, atol=1e-8)
    assert info == 0 and result.converged
    assert_allclose(result.x, check, atol=1e-8)
    print(
        f"CG sparse | n={n}  nonzeros={sparse.nnz}  steps={result.steps}  residual={result.residual_norm:.3e}"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        compare_direct()
        compare_fit()
        sensitivity()
        iterations()
