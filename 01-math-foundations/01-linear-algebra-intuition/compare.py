"""Verify the hand calculations with optional numerical libraries on CPU."""

import argparse

from geometry import (
    cosine,
    dot,
    gram_schmidt,
    magnitude,
    matmul,
    matvec,
    project,
    rank,
    transpose,
    unit,
)
from main import EXPAND, FEATURES, QUERY, WEIGHTS, display


def check_numpy() -> None:
    import numpy as np

    a = np.array(QUERY)
    b = np.array([10.0, 0.0])
    close = np.testing.assert_allclose
    close(magnitude(QUERY), np.linalg.norm(a))
    close(unit(QUERY), a / np.linalg.norm(a))
    close(dot(QUERY, tuple(b)), a @ b)
    close(cosine(QUERY, tuple(b)), (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    close(project(QUERY, tuple(b)), (a @ b) / (b @ b) * b)
    close(matmul(WEIGHTS, EXPAND), np.array(WEIGHTS) @ np.array(EXPAND))
    layer = np.array(WEIGHTS) @ (np.array(EXPAND) @ a)
    close(matvec(WEIGHTS, matvec(EXPAND, QUERY)), layer)
    np.testing.assert_equal(rank(FEATURES), int(np.linalg.matrix_rank(FEATURES)))

    # QR works on columns. Compare the planes even if a basis arrow flips sign.
    matrix = np.array(EXPAND, dtype=float)
    q, r = np.linalg.qr(matrix, mode="reduced")
    manual = np.array(gram_schmidt(transpose(EXPAND))).T
    close(manual.T @ manual, np.eye(2), atol=1e-12)
    close(q.T @ q, np.eye(2), atol=1e-12)
    close(q @ r, matrix, atol=1e-12)
    close(q @ q.T, manual @ manual.T, atol=1e-12)
    print(f"NumPy {np.__version__} | vectors, projection, products, rank and QR passed")


def check_torch() -> None:
    import torch
    from torch.nn.functional import linear

    x = torch.tensor(QUERY, dtype=torch.float64, requires_grad=True)
    b = x.new_tensor([10.0, 0.0])
    score = torch.dot(x, b)
    score.backward()
    torch.testing.assert_close(x.grad, b)
    torch.testing.assert_close(score, x.new_tensor(dot(QUERY, (10, 0))))

    features = matvec(EXPAND, QUERY)
    output = linear(x.new_tensor(features), x.new_tensor(WEIGHTS), bias=None)
    torch.testing.assert_close(output, x.new_tensor(matvec(WEIGHTS, features)))
    print(
        f"PyTorch {torch.__version__} | layer={display(tuple(output.tolist()))} | dot gradient={display(tuple(x.grad.tolist()))}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", action="store_true", help="Also check CPU tensors")
    options = parser.parse_args()
    check_numpy()
    if options.torch:
        check_torch()
