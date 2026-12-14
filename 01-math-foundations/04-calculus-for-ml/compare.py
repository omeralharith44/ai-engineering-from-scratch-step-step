"""Independent CPU checks for the calculations in the core lab."""

import argparse
import math

from calculus import curvature, derivative, gradient, hessian_2d, jacobian
from model import RATE, SAMPLES, START, binary_loss, mse_and_gradient, update


def check_numpy() -> None:
    import numpy as np

    close = np.testing.assert_allclose
    x, y = np.asarray(SAMPLES).T
    design = np.column_stack((x, np.ones_like(x)))
    expected = np.array(START)
    point = START
    for step in range(601):
        loss, slopes = mse_and_gradient(point)
        residual = design @ expected - y
        vector = 2 * design.T @ residual / len(x)
        close(point, expected, atol=1e-12, rtol=1e-12)
        close(loss, np.mean(residual**2), atol=1e-12, rtol=1e-12)
        close(slopes, vector, atol=1e-12, rtol=1e-12)
        if step < 600:
            expected -= RATE * vector
            point = update(point, slopes, RATE)
    close(point, np.linalg.lstsq(design, y, rcond=None)[0], atol=2e-5, rtol=0)
    numeric = hessian_2d(lambda p: mse_and_gradient(p)[0], (2, 4))
    exact = 2 * design.T @ design / len(x)
    close(numeric, exact, atol=1e-8)
    close(curvature(numeric)[0], np.linalg.eigvalsh(exact), atol=1e-8)
    close(jacobian(lambda p: tuple(design @ p), START), design, atol=1e-9)
    print(
        f"NumPy {np.__version__} | 601 states, least squares, Jacobian and Hessian passed"
    )


def check_torch() -> None:
    import torch
    from torch.nn import functional as F

    dtype = torch.float64
    x, y = torch.tensor(SAMPLES, dtype=dtype, device="cpu").T

    def objective(p):
        return F.mse_loss(p[0] * x + p[1], y)

    parameters = torch.tensor(START, dtype=dtype, requires_grad=True, device="cpu")
    torch.autograd.gradcheck(objective, (parameters,))
    loss = objective(parameters)
    loss.backward()
    expected, slopes = mse_and_gradient(START)
    torch.testing.assert_close(loss, parameters.new_tensor(expected))
    torch.testing.assert_close(parameters.grad, parameters.new_tensor(slopes))
    central = gradient(lambda p: mse_and_gradient(p)[0], START)
    torch.testing.assert_close(parameters.grad, parameters.new_tensor(central))
    hessian = torch.autograd.functional.hessian(objective, parameters)
    torch.testing.assert_close(
        hessian,
        parameters.new_tensor(hessian_2d(lambda p: mse_and_gradient(p)[0], START)),
    )
    print(
        f"PyTorch {torch.__version__} | CPU float64 | loss={loss.item():g} gradient={parameters.grad.tolist()} gradcheck passed"
    )
    for label in (0, 1):
        for score in (-1000.0, -2.0, 0.0, 2.0, 1000.0):
            z = parameters.new_tensor(score, requires_grad=True)
            actual = F.binary_cross_entropy_with_logits(z, z.new_tensor(label))
            actual.backward()
            value, slope = binary_loss(score, label)
            numeric = derivative(lambda t: binary_loss(t, label)[0], score)
            if not (
                math.isclose(actual.item(), value, abs_tol=1e-12)
                and math.isclose(z.grad.item(), slope, abs_tol=1e-12)
                and math.isclose(numeric, slope, abs_tol=1e-8)
            ):
                raise AssertionError(
                    f"Binary loss mismatch at {score} for label {label}"
                )
    print("PyTorch | Hessian and 10 binary loss values and slopes passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--torch", action="store_true", help="Include CPU autograd checks"
    )
    args = parser.parse_args()
    check_numpy()
    if args.torch:
        check_torch()
