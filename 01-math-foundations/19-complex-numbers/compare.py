"""Independent checks against Python complex, NumPy and PyTorch on CPU."""

import cmath
import math
import random

import numpy as np
import torch
from plane import Pair, unit
from rotations import dot, encoding, rotate_features, transform


def native(z: Pair) -> complex:
    return complex(z.real, z.imag)


def basic() -> None:
    rng = random.Random(19)
    errors = []
    for _ in range(500):
        z = Pair(rng.uniform(-10, 10), rng.uniform(-10, 10))
        w = Pair(rng.uniform(-10, 10), rng.uniform(-10, 10))
        a, b = native(z), native(w)
        for actual, reference in (
            (z + w, a + b),
            (z - w, a - b),
            (z * w, a * b),
            (z / w, a / b),
            (z.conjugate(), a.conjugate()),
            (Pair.polar(abs(z), z.phase()), a),
            (unit(w.real), cmath.exp(1j * w.real)),
        ):
            errors.append(abs(native(actual) - reference))
    if max(errors) > 1e-11:
        raise ArithmeticError("Arithmetic disagreement.")
    print(
        f"Python complex and cmath | {len(errors)} checks  max error={max(errors):.3e}"
    )


def spectra() -> None:
    rng = np.random.default_rng(119)
    forward, inverse = [], []
    for n in (1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64):
        for _ in range(5):
            a = rng.standard_normal(n) + 1j * rng.standard_normal(n)
            values = [Pair(float(z.real), float(z.imag)) for z in a]
            for inv, expected, errors in (
                (False, np.fft.fft(a), forward),
                (True, np.fft.ifft(a), inverse),
            ):
                actual = np.array([native(z) for z in transform(values, inverse=inv)])
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
                errors.append(float(np.max(np.abs(actual - expected))))
    print(
        f"NumPy | {len(forward)} complex signals  DFT gap={max(forward):.3e}  inverse gap={max(inverse):.3e}"
    )


def positional() -> None:
    generator = torch.Generator(device="cpu").manual_seed(219)
    maximum = 0.0
    count = 0
    for width in (2, 4, 8, 16, 64):
        omega = torch.pow(
            10000.0, -torch.arange(0, width, 2, dtype=torch.float64) / width
        )
        for position in range(20):
            a, b = torch.randn((2, width), generator=generator, dtype=torch.float64)
            phase = position * omega
            pe = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten()
            np.testing.assert_allclose(
                encoding(position, width), pe.numpy(), atol=1e-12, rtol=1e-12
            )
            as_complex = torch.view_as_complex(a.reshape(-1, 2))
            factor = torch.polar(torch.ones_like(phase), phase)
            ref = torch.view_as_real(as_complex * factor).flatten()
            real = rotate_features(a.tolist(), position)
            np.testing.assert_allclose(real, ref.numpy(), atol=1e-12, rtol=1e-12)
            offset = position % 5 - 2
            key = rotate_features(b.tolist(), position + offset)
            rel = rotate_features(b.tolist(), offset)
            maximum = max(maximum, abs(dot(real, key) - dot(a.tolist(), rel)))
            if not math.isclose(
                math.hypot(*real), torch.linalg.vector_norm(a).item(), rel_tol=1e-12
            ):
                raise ArithmeticError("Rotation changed length.")
            count += 1
    if maximum > 1e-10:
        raise ArithmeticError("Relative score disagreement.")
    print(
        f"PyTorch CPU | {count} encodings and pair rotations  max relative-position identity error={maximum:.3e}"
    )


if __name__ == "__main__":
    basic()
    spectra()
    positional()
