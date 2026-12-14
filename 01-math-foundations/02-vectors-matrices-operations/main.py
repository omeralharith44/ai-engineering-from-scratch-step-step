"""Trace two incident windows through a dense layer and diagnose a bias error."""

import random

from algebra import Matrix, Vector

# One window per row, in (retries, timeouts) order.
WINDOWS = Matrix([[3, 4], [6, 1]])
WEIGHTS = Matrix([[1, 1], [2, -1]])
BIAS = Matrix([[-5, -3]])


def affine(batch: Matrix, weights: Matrix, bias: Matrix) -> Matrix:
    """Use the same offset for each output across every example."""
    expected = (1, weights.shape[0])
    if bias.shape != expected:
        raise ValueError(f"Expected one bias row {expected}, got {bias.shape}")
    return batch @ weights.T + bias


def dense(batch: Matrix, weights: Matrix, bias: Matrix) -> Matrix:
    return affine(batch, weights, bias).relu()


def single_window(window: Vector) -> Matrix:
    """Use the column convention as an independent check on the batch layout."""
    return (WEIGHTS @ window.column() + BIAS.T).relu()


def two_layers(seed: int = 7) -> tuple[Matrix, Matrix, Matrix]:
    """Run a reproducible 3 -> 4 -> 2 shape check with untrained weights."""
    rng = random.Random(seed)

    def weights(outputs: int, inputs: int) -> Matrix:
        return Matrix(
            [rng.uniform(-1, 1) for _ in range(inputs)] for _ in range(outputs)
        )

    x = Vector((3, 4, 7)).column()
    hidden = (weights(4, 3) @ x + Matrix.zeros(4, 1)).relu()
    output = weights(2, 4) @ hidden + Matrix.zeros(2, 1)
    return x, hidden, output


def show(matrix: Matrix) -> str:
    rows = [", ".join(f"{value:.6g}" for value in row) for row in matrix.data]
    return "[" + " | ".join(rows) + "]"


def main() -> None:
    raw = WINDOWS @ WEIGHTS.T
    shifted = affine(WINDOWS, WEIGHTS, BIAS)
    result = dense(WINDOWS, WEIGHTS, BIAS)
    # Deliberate bug. Two windows and two outputs hide the axis mix-up.
    wrong = (raw + BIAS.T).relu()
    separate = Matrix(single_window(Vector(row)).T.data[0] for row in WINDOWS.data)
    if result != separate:
        raise RuntimeError("Batch and single-window results disagree")

    print(f"X * W.T = {show(WINDOWS * WEIGHTS.T)}")
    print(f"X @ W.T = {show(raw)}")
    print(f"Before ReLU = {show(shifted)}")
    print(f"Correct bias {BIAS.shape} -> {show(result)}")
    print(f"Wrong bias {BIAS.T.shape} -> {show(wrong)}")
    print(f"Scored individually -> {show(separate)}")
    inverse = WEIGHTS.inverse()
    print(
        f"det(W) = {WEIGHTS.determinant():g} | W @ inverse = {show(WEIGHTS @ inverse)}"
    )
    print(f"Recovered before ReLU = {show((shifted - BIAS) @ inverse.T)}")
    for seed in (7, 42):
        x, hidden, output = two_layers(seed)
        print(f"Seed {seed} | {x.shape} -> {hidden.shape} -> {output.shape}")
        print(f"Hidden = {show(hidden)} | untrained output = {show(output)}")


if __name__ == "__main__":
    main()
