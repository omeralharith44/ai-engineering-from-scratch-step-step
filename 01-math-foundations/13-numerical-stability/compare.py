"""CPU checks against NumPy, SciPy and PyTorch using independent computations."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from gradients import POINT, TARGET, backward
from precision import bf16, fp16, fp32, magnitudes, round_trip, unit_gap, variance
from scipy import special
from stable import (
    binary_loss,
    clip,
    cross_entropy,
    layer_norm,
    log_softmax,
    logsumexp,
    sigmoid,
    softmax,
)


def formats() -> None:
    samples = [
        0.0,
        1.0,
        -1.0,
        -0.1,
        1e-8,
        2**-25,
        2**-24,
        1 + 2**-8,
        1 + 3 * 2**-8,
        math.pi,
        65504.0,
        65520.0,
        -100000.0,
    ]
    for cast, dtype in (
        (fp16, torch.float16),
        (bf16, torch.bfloat16),
        (fp32, torch.float32),
        (float, torch.float64),
    ):
        np.testing.assert_equal(unit_gap(cast)[0], torch.finfo(dtype).eps)
        source = torch.tensor(
            samples, dtype=torch.float32 if cast is bf16 else torch.float64
        )
        np.testing.assert_array_equal(
            [cast(x) for x in samples], source.to(dtype).double().numpy()
        )
    np.testing.assert_equal(unit_gap(fp32)[0], np.finfo(np.float32).eps)
    print("Four format gaps and 52 stored values agree.")
    for offset in (10**6, 10**8):
        values = np.arange(offset, offset + 3, dtype=np.float64)
        a = values.astype(np.float32)
        naive, online = variance(values, fp32)
        np.testing.assert_equal(naive, float((a * a).mean() - a.mean() * a.mean()))
        np.testing.assert_allclose(online, a.var(dtype=np.float64), rtol=1e-6)
        print(
            f"Offset {offset}: exact input variance={values.var():.6f}  variance after cast={a.var(dtype=np.float64):.6f}"
        )
    g = np.asarray(magnitudes(), dtype=np.float64)
    for scale in (1, 1024):
        expected = (g * scale).astype(np.float16).astype(float) / scale
        np.testing.assert_array_equal([round_trip(x, scale) for x in g], expected)
    print("All 20000 FP16 storage results match NumPy.")


def rows() -> None:
    rows = [
        [1.0, 2.0, 3.0],
        [100.0, 101.0, 102.0],
        [-1000.0] * 3,
        [1000.0, -1000.0, 0.0],
        [1e16] * 3,
        [50.0, 0.0, 0.0],
        [-1000.0, -999.0, -998.0],
    ]
    z = torch.tensor(rows, dtype=torch.float64)
    targets = torch.tensor([0, 2, 1, 1, 1, 0, 2])
    result = [
        cross_entropy(row, k) for row, k in zip(rows, targets.tolist(), strict=True)
    ]
    expected = F.cross_entropy(z, targets, reduction="none").numpy()
    np.testing.assert_allclose(result, expected, atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(
        [log_softmax(x) for x in rows], torch.log_softmax(z, dim=1).numpy(), atol=1e-14
    )
    np.testing.assert_allclose(
        [softmax(x) for x in rows], special.softmax(z.numpy(), axis=1), rtol=1e-13
    )
    np.testing.assert_allclose(
        [logsumexp(x) for x in rows], special.logsumexp(z.numpy(), axis=1), atol=1e-14
    )
    print(
        f"Seven rows: max absolute loss gap={max(abs(np.asarray(result)-expected)):.3e}"
    )
    logits = torch.tensor(
        [-1000.0, -50.0, -2.0, 0.0, 2.0, 50.0, 1000.0], dtype=torch.float64
    )
    for label in (0, 1):
        labels = torch.full_like(logits, label)
        np.testing.assert_allclose(
            [binary_loss(v, label) for v in logits.tolist()],
            F.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            ).numpy(),
            atol=1e-14,
        )
    np.testing.assert_allclose(
        [sigmoid(x) for x in logits.tolist()], special.expit(logits.numpy())
    )
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        partial = np.array([-105.0, -104.0, -103.0], dtype=np.float32)
        exps = np.exp(partial)
        direct = exps / exps.sum()
        np.testing.assert_array_equal(direct, [0.0, 0.0, 1.0])
        shifted = special.softmax(partial)
        np.testing.assert_allclose(shifted, softmax(partial.tolist()), rtol=1e-6)
        print(
            f"Offset -105: finite direct={direct.tolist()}  shifted winner={shifted[-1]:.6f}"
        )
        for offset in (100, -120):
            x = np.array([offset, offset + 1, offset + 2], dtype=np.float32)
            raw = np.exp(x)
            direct = raw / raw.sum()
            if not np.isnan(direct).all():
                raise AssertionError("Expected a failed direct float32 calculation.")
            print(
                f"Offset {offset}: raw exp={raw.tolist()}  direct softmax={direct.tolist()}"
            )
        print(
            "float32 probability loss at [1000, -1000]:",
            float(
                -np.log(
                    special.softmax(np.array([1000.0, -1000.0], dtype=np.float32))[1]
                )
            ),
        )
    print(f"Direct loss from logits: {result[3]:g}")


def gradients() -> None:
    x = torch.tensor(POINT, dtype=torch.float64, requires_grad=True)
    target = torch.tensor(TARGET, dtype=x.dtype)

    def loss(t: torch.Tensor) -> torch.Tensor:
        r = F.linear(t[9:], t[:6].reshape(3, 2), t[6:9]) - target
        return 0.5 * (r * r).sum()

    derivative = torch.autograd.grad(loss(x), x)[0]
    np.testing.assert_allclose(backward(POINT), derivative.numpy(), atol=1e-13)
    if not torch.autograd.gradcheck(loss, (x,)):
        raise AssertionError("PyTorch numerical gradient check failed.")
    print("Affine map: 11 derivatives agree with autograd. Gradcheck passed.")
    for scale in (1, 1024):
        # A small adjoint crosses an explicit FP16 boundary during the backward pass.
        weight = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
        loss32 = weight.half().float() * 1e-8
        gradient = torch.autograd.grad(loss32 * scale, weight)[0].item() / scale
        np.testing.assert_allclose(gradient, round_trip(1e-8, scale), atol=0, rtol=0)
        print(
            f"CPU backward through FP16, scale={scale}: restored gradient={gradient:.9e}"
        )
    a = torch.tensor([[1.0, 3.0, 6.0], [5.0, 5.0, 5.0]], dtype=torch.float64)
    np.testing.assert_allclose(
        [layer_norm(row) for row in a.tolist()],
        F.layer_norm(a, (3,)).numpy(),
        atol=1e-13,
    )
    grad = torch.tensor([3.0, 4.0], dtype=torch.float64)
    np.testing.assert_allclose(
        clip(grad.tolist(), 2.0, by_norm=True),
        (grad * (2 / torch.linalg.vector_norm(grad))).numpy(),
    )
    print("Layer normalization and norm clipping agree.")


if __name__ == "__main__":
    formats()
    rows()
    gradients()
