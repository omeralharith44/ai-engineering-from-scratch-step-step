"""Cross-check the small examples with independent NumPy and CPU PyTorch operations."""

import argparse
import random

from algebra import Matrix
from main import BIAS, WEIGHTS, WINDOWS, affine, dense, two_layers

CUBE = Matrix([[1, 2, 0], [0, 1, 1], [2, 0, 1]])


def check_numpy() -> None:
    import numpy as np

    x, w, b = (np.array(m.data) for m in (WINDOWS, WEIGHTS, BIAS))
    close = np.testing.assert_allclose
    close((WINDOWS * WEIGHTS.T).data, x * w.T)
    close((WINDOWS @ WEIGHTS.T).data, x @ w.T)
    close(affine(WINDOWS, WEIGHTS, BIAS).data, x @ w.T + b)
    close(dense(WINDOWS, WEIGHTS, BIAS).data, np.maximum(0, x @ w.T + b))
    wrong = np.maximum(0, x @ w.T + b.T)
    close(wrong, [[2, 0], [4, 8]])
    close(np.linalg.solve(w, (x @ w.T).T).T, x)
    for matrix in (WEIGHTS, CUBE):
        a = np.array(matrix.data)
        close(matrix.determinant(), np.linalg.det(a))
        close(matrix.inverse().data, np.linalg.inv(a), atol=1e-12)
        close((matrix @ matrix.inverse()).data, np.eye(len(a)), atol=1e-12)

    for seed in (7, 42):
        rng = random.Random(seed)
        first = np.array([rng.uniform(-1, 1) for _ in range(12)]).reshape(4, 3)
        second = np.array([rng.uniform(-1, 1) for _ in range(8)]).reshape(2, 4)
        inputs, hidden, output = two_layers(seed)
        expected = np.maximum(0, first @ np.array(inputs.data))
        close(hidden.data, expected)
        close(output.data, second @ expected, atol=1e-12)
    print(
        f"NumPy {np.__version__} | products, bias, inverse, solve and both seeds passed"
    )


def check_torch() -> None:
    import torch
    from torch.nn.functional import linear

    x, w, b = (
        torch.tensor(m.data, dtype=torch.float64) for m in (WINDOWS, WEIGHTS, BIAS)
    )
    # PyTorch expects one offset per output as a one-dimensional tensor.
    shifted = linear(x, w, b[0])
    expected = affine(WINDOWS, WEIGHTS, BIAS)
    torch.testing.assert_close(shifted, x.new_tensor(expected.data))
    torch.testing.assert_close(shifted.relu(), x.new_tensor(expected.relu().data))
    for row in x:
        single = linear(row, w, b[0]).relu()
        torch.testing.assert_close(single, (w @ row + b[0]).relu())
    print(f"PyTorch {torch.__version__} | linear and ReLU passed on CPU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--torch", action="store_true", help="Also run CPU tensor checks"
    )
    args = parser.parse_args()
    check_numpy()
    if args.torch:
        check_torch()
