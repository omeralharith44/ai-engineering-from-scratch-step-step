"""Independent matrix, eigenvector, gradient and noise checks."""

from random import Random

import numpy as np
import torch
from chain import Chain
from main import SERVICE, WEATHER, signal_demo
from processes import diffuse, walk


def steady(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(matrix.T)
    hits = np.flatnonzero(np.isclose(values, 1, atol=1e-10, rtol=0))
    if len(hits) != 1:
        raise ValueError("Expected exactly one stationary direction.")
    column = vectors[:, hits[0]].real
    law = column / column.sum()
    np.testing.assert_allclose(law @ matrix, law, atol=1e-12)
    if law.min() < -1e-12:
        raise ArithmeticError("Negative probability.")
    return law


def check_chains() -> None:
    rng = np.random.default_rng(22)
    cases = [SERVICE, WEATHER]
    for n in range(2, 12):
        for _ in range(5):
            matrix = rng.uniform(0.1, 1, (n, n))
            cases.append(Chain(matrix / matrix.sum(axis=1, keepdims=True)))
    largest = 0.0
    for model in cases:
        p = np.asarray(model.rows)
        pi = steady(p)
        for start in range(model.size):
            np.testing.assert_allclose(
                model.after(start, 7), np.linalg.matrix_power(p, 7)[start], atol=1e-12
            )
            largest = max(largest, float(np.max(np.abs(pi - model.power_limit(start)))))
    assert largest < 1e-10
    print(f"NumPy | {len(cases)} chains  maximum equilibrium gap={largest:.3e}")


def check_paths() -> None:
    for dim in (1, 2):
        for seed in range(20):
            rng = Random(seed)
            steps = np.zeros((300, dim))
            for row in steps:
                # Draw the axis before the sign to replay the same stream.
                axis = rng.randrange(dim)
                row[axis] = 1 if rng.getrandbits(1) else -1
            np.testing.assert_array_equal(
                walk(300, dim, Random(seed))[1:], steps.cumsum(axis=0)
            )
    history, retained, _, estimate = signal_demo()
    bins = np.fft.rfft(history[-1])
    bins[np.arange(len(bins)) != 3] = 0
    expected = np.fft.irfft(bins, n=256) / np.sqrt(retained[-1])
    np.testing.assert_allclose(estimate, expected, atol=1e-12)
    print("NumPy | 40 walk paths and frequency projection passed")


def check_tensor() -> None:
    x = torch.linspace(-2, 2, 81, dtype=torch.float64, requires_grad=True)
    ((x * x - 1) ** 2).sum().backward()
    torch.testing.assert_close(x.grad, 4 * x * (x * x - 1))
    signal = [1.0, -0.25, 0.75]
    schedule = [0.001 + 0.049 * i / 99 for i in range(100)]
    path, _, _ = diffuse(signal, schedule, Random(7))
    rng = Random(7)
    z = torch.tensor(
        [[rng.gauss(0, 1) for _ in signal] for _ in schedule], dtype=torch.float64
    )
    b = torch.tensor(schedule, dtype=torch.float64)
    alpha = torch.cumprod(1 - b, dim=0)
    # Unroll all increments with cumulative products, independently of the loop.
    expected = alpha.sqrt()[:, None] * (
        torch.tensor(signal, dtype=torch.float64)
        + torch.cumsum(z * (b / alpha).sqrt()[:, None], 0)
    )
    gap = (torch.tensor(path[1:], dtype=torch.float64) - expected).abs().max().item()
    assert gap < 1e-12
    print(f"PyTorch CPU | 81 gradients  100 diffusion steps  gap={gap:.3e}")


if __name__ == "__main__":
    check_chains()
    check_paths()
    check_tensor()
