"""One-sided measurements for real data and complete, uncentered frames."""

import math
from cmath import phase
from collections.abc import Sequence
from dataclasses import dataclass

from fourier import fft


@dataclass(frozen=True)
class Bin:
    index: int
    hz: float
    value: complex
    amplitude: float
    phase_rad: float | None

    @property
    def raw_power(self) -> float:
        """Squared magnitude before averaging, folding or normalization."""
        return abs(self.value) ** 2


def _positive_size(size: int) -> None:
    if type(size) is not int or size < 1:
        raise ValueError("Expected a positive integer length.")


def _real(values: Sequence[float]) -> list[float]:
    if any(isinstance(v, complex) for v in values):
        raise ValueError("One-sided analysis requires real samples.")
    data = [float(v) for v in values]
    if not data or not all(map(math.isfinite, data)):
        raise ValueError("Expected a nonempty sequence of finite real samples.")
    return data


def window(size: int, name: str) -> list[float]:
    """Symmetric tapers use size - 1 in the denominator."""
    _positive_size(size)
    if name not in ("rectangular", "hann", "hamming", "blackman"):
        raise ValueError("Unknown window.")
    if size == 1 or name == "rectangular":
        return [1.0] * size
    if size == 2 and name in ("hann", "blackman"):
        raise ValueError("This two-point taper has zero gain.")
    a, b, c = {
        "hann": (0.5, 0.5, 0.0),
        "hamming": (0.54, 0.46, 0.0),
        "blackman": (0.42, 0.50, 0.08),
    }[name]
    angles = (math.tau * n / (size - 1) for n in range(size))
    return [a - b * math.cos(t) + c * math.cos(2 * t) for t in angles]


def analyze(
    samples: Sequence[float],
    rate_hz: float,
    *,
    taper: str = "rectangular",
    n_fft: int | None = None,
) -> list[Bin]:
    """Give each conjugate pair one amplitude. Retain the original complex bin."""
    if not math.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    data = _real(samples)
    size = len(data) if n_fft is None else n_fft
    _positive_size(size)
    if size < len(data):
        raise ValueError("Transform length would discard samples.")
    weights = window(len(data), taper)
    gain = math.fsum(weights)
    weighted = [v * w for v, w in zip(data, weights, strict=True)]
    bins = fft(weighted + [0.0] * (size - len(data)))
    floor = 1e-12 * max(map(abs, bins))
    result = []
    for k in range(size // 2 + 1):
        value = bins[k]
        copies = 1 if k == 0 or 2 * k == size else 2
        result.append(
            Bin(
                k,
                k * rate_hz / size,
                value,
                copies * abs(value) / gain,
                phase(value) if abs(value) > floor else None,
            )
        )
    return result


def stft(
    samples: Sequence[float], frame_size: int, hop: int, *, taper: str = "hann"
) -> list[list[complex]]:
    """Return frames by frequency. Drop an incomplete tail and omit padding."""
    _positive_size(frame_size)
    _positive_size(hop)
    data = _real(samples)
    if frame_size > len(data) or hop > frame_size:
        raise ValueError("Require hop <= frame size <= signal length.")
    weights = window(frame_size, taper)
    frames = []
    for start in range(0, len(data) - frame_size + 1, hop):
        weighted = [data[start + n] * w for n, w in enumerate(weights)]
        frames.append(fft(weighted)[: frame_size // 2 + 1])
    return frames
