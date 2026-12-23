"""Independent CPU checks for derivatives, curvature and constrained minima."""

import math

import numpy as np
import torch
from constraints import Allocation, project, projected_fit
from curvature import TIMING, VALLEY, spectrum
from scipy.optimize import minimize as scipy_minimize
from solvers import minimize


def derivatives() -> None:
    design = torch.tensor(
        [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]], dtype=torch.float64
    )
    observed = torch.tensor([8.0, 12.0, 14.0, 17.0], dtype=torch.float64)
    rng = np.random.default_rng(18)
    worst = 0.0
    for objective, formula in (
        (TIMING, lambda w: ((design @ w - observed) ** 2).sum()),
        (VALLEY, lambda w: (1 - w[0]) ** 2 + 100 * (w[1] - w[0] ** 2) ** 2),
    ):
        for p in rng.uniform(-2.0, 2.0, size=(50, 2)):
            v = torch.tensor(p, dtype=torch.float64)
            g = torch.autograd.functional.jacobian(formula, v).numpy()
            h = torch.autograd.functional.hessian(formula, v).numpy()
            xx, xy, yy = objective.hessian(p)
            expected = np.array([[xx, xy], [xy, yy]])
            np.testing.assert_allclose(g, objective.gradient(p), atol=1e-10, rtol=1e-12)
            np.testing.assert_allclose(h, expected, atol=1e-10, rtol=1e-12)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(h), spectrum((xx, xy, yy)), atol=1e-10, rtol=1e-12
            )
            worst = max(worst, float(np.max(np.abs(h - expected))))
    print(
        f"PyTorch CPU + NumPy | 100 gradients, Hessians and spectra  max Hessian gap={worst:.2e}"
    )


def timing() -> None:
    design = np.column_stack((np.ones(4), np.arange(1, 5)))
    observed = np.array([8, 12, 14, 17])
    x = np.linalg.lstsq(design, observed, rcond=None)[0]
    run = minimize(TIMING, (0.0, 0.0))
    np.testing.assert_allclose(x, run.points[-1], atol=1e-10)
    check = scipy_minimize(
        TIMING.value,
        [0.0, 0.0],
        jac=TIMING.gradient,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-14},
    )
    if not check.success:
        raise ArithmeticError(check.message)
    np.testing.assert_allclose(check.x, x, atol=1e-8, rtol=1e-9)
    print(f"Timing | lstsq, Newton and L-BFGS-B  SSE={check.fun:.6f}")


def slsqp(target, kind, fun, jacobian):
    result = scipy_minimize(
        lambda z: np.sum((z - target) ** 2),
        [0.0, 0.0],
        jac=lambda z: 2 * (z - target),
        method="SLSQP",
        constraints={"type": kind, "fun": fun, "jac": jacobian},
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not result.success:
        raise ArithmeticError((result.message, target, result.x, fun(result.x)))
    return result.x


def constraints() -> None:
    worst = 0.0
    for b in np.arange(2.0, 12.01, 0.5):
        for eq in (True, False):
            model = Allocation(float(b), eq)
            result = model.solve()
            reference = slsqp(
                np.array(model.target),
                "eq" if eq else "ineq",
                lambda z: b - z[0] - 2 * z[1],
                lambda z: np.array([-1.0, -2.0]),
            )
            if not result.verified() or not model.iterate()[1].verified():
                raise ArithmeticError("Optimality check failed.")
            worst = max(worst, math.dist(reference, result.point))
    if worst > 1e-6:
        raise ArithmeticError("Constraint solutions disagree.")
    print(f"SciPy SLSQP | 42 budget cases  largest distance={worst:.2e}")
    # Four linear inequalities avoid differentiating absolute values at zero.
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    for norm, rule in ((1, lambda z: 1 - signs @ z), (2, lambda z: 1 - z @ z)):
        for target in ((3.0, 2.0), (-1.0, 4.0), (-2.0, -2.0), (0.25, -0.25)):
            ref = slsqp(
                np.array(target),
                "ineq",
                rule,
                (lambda z: -signs) if norm == 1 else (lambda z: -2 * z),
            )
            exact = project(target, 1.0, norm)
            _, iterative = projected_fit(target, norm)
            np.testing.assert_allclose(exact, iterative, atol=2e-11)
            np.testing.assert_allclose(ref, exact, atol=1e-6)
            if (
                abs(np.linalg.norm(ref, ord=norm) - np.linalg.norm(exact, ord=norm))
                > 1e-7
            ):
                raise ArithmeticError("The projected norms disagree.")
    print("Norm balls | 8 closed-form, projected and SLSQP solutions agree")


if __name__ == "__main__":
    derivatives()
    timing()
    constraints()
