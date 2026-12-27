"""Independent CPU checks for transforms, convolution, framing and position pairs."""

from collections.abc import Sequence

import numpy as np
import torch
from fourier import dft, fft, fft_convolution, idft, ifft
from main import RATE, TAPERS, latency, switches
from scipy import signal
from spectrum import analyze, stft


def check(actual: Sequence | np.ndarray, expected: np.ndarray) -> float:
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    return float(np.max(np.abs(np.asarray(actual) - expected)))


def check_transforms() -> None:
    rng = np.random.default_rng(17)
    forward = reverse = convolution = spectrum = 0.0
    for size in range(1, 65):
        x = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        h = rng.standard_normal(7) + 1j * rng.standard_normal(7)
        forward = max(
            forward, check(fft(x), np.fft.fft(x)), check(dft(x), np.fft.fft(x))
        )
        reverse = max(
            reverse, check(ifft(x), np.fft.ifft(x)), check(idft(x), np.fft.ifft(x))
        )
        convolution = max(
            convolution,
            check(fft_convolution(x, h), signal.fftconvolve(x, h, mode="full")),
        )
        result = analyze(x.real, RATE)
        check([p.hz for p in result], np.fft.rfftfreq(size, 1 / RATE))
        spectrum = max(spectrum, check([p.value for p in result], np.fft.rfft(x.real)))
    print(
        f"NumPy | lengths 1..64  forward={forward:.3e}  inverse={reverse:.3e}  real={spectrum:.3e}"
    )
    print(f"SciPy | 64 full complex convolutions  gap={convolution:.3e}")


def check_windows() -> None:
    x = np.array(latency()) - 100
    worst = 0.0
    for name in TAPERS:
        kind = "boxcar" if name == "rectangular" else name
        w = signal.get_window(kind, len(x), fftbins=False)
        amplitudes = abs(np.fft.rfft(x * w, n=256)) / w.sum()
        amplitudes[1:-1] *= 2
        actual = analyze(x, RATE, taper=name, n_fft=256)
        worst = max(worst, check([p.amplitude for p in actual], amplitudes))
    print(f"SciPy and NumPy | four padded amplitude spectra  gap={worst:.3e}")


def check_frames() -> None:
    worst = 0.0
    for data in (switches(), switches()[::-1]):
        for length, hop in ((16, 4), (15, 5), (24, 7)):
            rows = stft(data, length, hop)
            expected = torch.stft(
                torch.tensor(data, dtype=torch.float64),
                n_fft=length,
                hop_length=hop,
                window=torch.hann_window(length, periodic=False, dtype=torch.float64),
                center=False,
                onesided=True,
                normalized=False,
                return_complex=True,
            )
            worst = max(worst, check(rows, expected.T.numpy()))
    print(f"PyTorch CPU | six complex STFT matrices  gap={worst:.3e}")


def check_positions() -> None:
    """Expand paired similarities and compare with one cosine per offset."""
    positions = np.arange(512)
    rates = 10000.0 ** (-np.arange(0, 128, 2) / 128)
    angles = positions[:, None] * rates
    vectors = np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(512, 128)
    distances = np.abs(positions[:, None] - positions)
    by_offset = np.cos(angles).sum(axis=1)
    error = check(vectors @ vectors.T, by_offset[distances])
    print(f"Position pairs | 512 x 512 scores  width=128  gap={error:.3e}")
    print(f"Offset 11 | {by_offset[11]:.4f}  offset 12 | {by_offset[12]:.4f}")


if __name__ == "__main__":
    check_transforms()
    check_windows()
    check_frames()
    check_positions()
