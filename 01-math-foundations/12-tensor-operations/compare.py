"""CPU checks against independent NumPy and PyTorch calculations."""

import math

import numpy as np
import torch
from operations import attention_trace, einsum, masked_mean, pairwise
from tensor import Tensor, broadcast_shape


def scratch(x: np.ndarray) -> Tensor:
    return Tensor(x.flat, x.shape)


def array(x: Tensor) -> np.ndarray:
    return np.fromiter(x.values(), dtype=float).reshape(x.shape)


def check(x: Tensor, expected: np.ndarray, torch_result: torch.Tensor) -> float:
    actual = array(x)
    if not (actual.shape == np.shape(expected) == tuple(torch_result.shape)):
        raise AssertionError("Shape mismatch.")
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual, torch_result.numpy(), rtol=1e-11, atol=1e-12)
    return float(np.max(np.abs(actual - expected), initial=0))


def views() -> None:
    a = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    x = scratch(a)
    t = torch.from_numpy(a)
    y = x.transpose(0, 1)
    check(y, a.T, t.transpose(0, 1))
    check(x.reshape((3, 2)), a.reshape(3, 2), t.reshape(3, 2))
    if not np.array_equal(a.transpose(0, 1), a):
        raise AssertionError("NumPy transpose takes a complete axis order.")
    if not np.shares_memory(a.T, a) or y.storage is not x.storage:
        raise AssertionError("Transpose unexpectedly copied data.")
    print(f"NumPy strides in bytes: {a.strides} -> {a.T.strides}")
    print(f"PyTorch strides in elements: {t.stride()} -> {t.T.stride()}")
    try:
        t.T.view(-1)
    except RuntimeError:
        print("Transposed view(-1) rejected as expected.")
    else:
        raise AssertionError("Expected incompatible strides.")
    flat = t.T.reshape(-1)
    check(y.flatten(), a.T.reshape(-1), flat)
    if flat.data_ptr() == t.data_ptr():
        raise AssertionError("Transposed flatten should require a copy here.")
    sliced = torch.arange(24).reshape(4, 6)[:, ::2]
    if sliced.is_contiguous() or sliced.view(-1).data_ptr() != sliced.data_ptr():
        raise AssertionError("A regular step of two should allow a flat view.")
    print(
        f"Non-contiguous {sliced.stride()} accepts view(-1) with stride {sliced.view(-1).stride()}."
    )
    print(
        "Row-major and column-major buffers:",
        a.ravel(order="C").astype(int).tolist(),
        a.ravel(order="F").astype(int).tolist(),
    )


def broadcasting() -> None:
    shapes = [
        (),
        (1,),
        (0,),
        (3,),
        (2, 1),
        (2, 0),
        (3, 1),
        (1, 4),
        (2, 1, 3),
        (1, 4, 3),
        (8, 1, 6, 1),
        (7, 1, 5),
    ]
    valid = invalid = 0
    for a in shapes:
        for b in shapes:
            try:
                target = np.broadcast_shapes(a, b)
            except ValueError:
                try:
                    broadcast_shape(a, b)
                except ValueError:
                    invalid += 1
                    continue
                raise AssertionError("Accepted incompatible shapes.")
            if (
                broadcast_shape(a, b) != target
                or torch.broadcast_shapes(a, b) != target
            ):
                raise AssertionError("Different broadcast shapes.")
            left, right = (
                np.arange(math.prod(s), dtype=float).reshape(s) for s in (a, b)
            )
            check(
                scratch(left) + scratch(right),
                left + right,
                torch.from_numpy(left) + torch.from_numpy(right),
            )
            valid += 1
    print(f"Broadcast grid: {valid} valid, {invalid} incompatible shape pairs.")
    x = np.arange(1, 19, dtype=float).reshape(1, 3, 2, 3)
    factors = np.array([1.0, 10.0, 100.0])
    for f in (factors, factors.reshape(1, 3, 1, 1)):
        check(scratch(x) * scratch(f), x * f, torch.from_numpy(x) * torch.from_numpy(f))
    p = np.array([[0.0, 0.0], [3.0, 4.0]])
    q = np.array([[0.0, 4.0], [3.0, 0.0]])
    check(
        pairwise(scratch(p), scratch(q)),
        np.linalg.norm(p[:, None] - q, axis=-1),
        torch.cdist(torch.from_numpy(p), torch.from_numpy(q)),
    )
    features = np.arange(24.0, dtype=float).reshape(2, 3, 4)
    mask = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
    means = np.stack(
        [row[keep].mean(0) for row, keep in zip(features, mask, strict=True)]
    )
    selected = [
        row[keep].mean(0)
        for row, keep in zip(
            torch.from_numpy(features), torch.from_numpy(mask), strict=True
        )
    ]
    check(masked_mean(scratch(features), scratch(mask)), means, torch.stack(selected))
    check(
        scratch(features).mean((0, 2), True),
        features.mean((0, 2), keepdims=True),
        torch.from_numpy(features).mean((0, 2), keepdim=True),
    )
    print("Width and channel scaling, distances, masked and multi-axis means agree.")


def gallery() -> None:
    recipes = [
        "i,i->",
        "i,j->ij",
        "ij,j->i",
        "ij,jk->ik",
        "bij,bjk->bik",
        "bi,bj->bij",
        "ij,ij->",
        "ijk,jkl->il",
        "ii->",
        "ii->i",
        "ij->i",
        "ij->j",
        "ij->ji",
        "ij,ij->ij",
        "i,ij,j->",
        "bhtd,bhsd->bhts",
        "bhts,bhsd->bhtd",
        "bd,od->bo",
    ]
    lengths = dict(i=3, j=4, k=2, l=5, b=2, h=2, t=3, s=5, d=4, o=3)
    rng = np.random.default_rng(7)
    gap = 0.0
    for spec in recipes:
        operands = [
            rng.normal(size=tuple(lengths[c] for c in term))
            for term in spec.split("->")[0].split(",")
        ]
        result = einsum(spec, *map(scratch, operands))
        error = check(
            result,
            np.einsum(spec, *operands),
            torch.einsum(spec, *map(torch.from_numpy, operands)),
        )
        gap = max(gap, error)
    print(f"Einsum: {len(recipes)} expressions agree. Max NumPy gap={gap:.2e}")


def verify_trace() -> None:
    # Match the reference draw order. Use independent matrix products for validation.
    rng = np.random.RandomState(42)
    x = rng.randn(2, 8, 64)
    matrices = [rng.randn(64, 64) * 0.02 for _ in range(4)]
    trace = attention_trace(scratch(x), tuple(map(scratch, matrices)), 4)
    q, k, v = [(x @ w).reshape(2, 8, 4, 16).swapaxes(1, 2) for w in matrices[:3]]
    scores = (q @ k.swapaxes(-1, -2)) / 4
    exp = np.exp(scores - scores.max(-1, keepdims=True))
    weights = exp / exp.sum(-1, keepdims=True)
    merged = (weights @ v).swapaxes(1, 2).reshape(x.shape)
    output = merged @ matrices[-1]
    tx = torch.from_numpy(x)
    tq, tk, tv = [
        (tx @ torch.from_numpy(w)).reshape(2, 8, 4, 16).transpose(1, 2)
        for w in matrices[:3]
    ]
    ts = tq @ tk.transpose(-1, -2) / 4
    tw = torch.softmax(ts, dim=-1)
    tm = (tw @ tv).transpose(1, 2).reshape(tx.shape)
    check(trace["scores"], scores, ts)
    check(trace["weights"], weights, tw)
    check(trace["merge"], merged, tm)
    gap = check(trace["output"], output, tm @ torch.from_numpy(matrices[-1]))
    sums = array(trace["weights"].sum(-1))
    np.testing.assert_allclose(sums, 1.0, atol=1e-12, rtol=0)
    print(
        f"Trace: {sums.size} normalized rows. Final shape={output.shape}  max NumPy gap={gap:.2e}"
    )


if __name__ == "__main__":
    views()
    broadcasting()
    gallery()
    verify_trace()
