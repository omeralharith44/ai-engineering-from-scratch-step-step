"""Find repeated changes in a synthetic service trace measured in milliseconds."""

import math
import random
from collections.abc import Sequence
from statistics import fmean

from fourier import (
    circular_convolution,
    dft,
    direct_convolution,
    fft,
    fft_convolution,
    idft,
    ifft,
)
from spectrum import analyze, stft

RATE = 16
COUNT = 64
TAPERS = ("rectangular", "hann", "hamming", "blackman")


def tone(hz: float, *, size: int = COUNT, rate: int = RATE) -> list[float]:
    return [math.cos(math.tau * hz * n / rate) for n in range(size)]


def latency() -> list[float]:
    return [
        100
        + 8 * math.cos(math.tau * 2 * n / RATE)
        + 3 * math.sin(math.tau * 5 * n / RATE)
        for n in range(COUNT)
    ]


def switches() -> list[float]:
    """Two seconds at each frequency, measured relative to the baseline."""
    return tone(2, size=32) + tone(5, size=32)


def gap(a: Sequence[complex], b: Sequence[complex]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def inspect_trace() -> None:
    data = latency()
    baseline = fmean(data)
    centered = [x - baseline for x in data]
    bins = fft(data)
    print(f"Latency | N={len(data)}  rate={RATE} Hz  mean={baseline:.2f} ms")
    print("bin    Hz     |X|    amplitude_ms   phase_deg    raw_power")
    for point in analyze(data, RATE):
        if point.phase_rad is not None:
            print(
                f"{point.index:3}  {point.hz:4.1f}  {abs(point.value):6.1f}"
                f"  {point.amplitude:14.2f}  {math.degrees(point.phase_rad):z10.1f}"
                f"  {point.raw_power:11.1f}"
            )
    print(f"DFT vs FFT | max gap={gap(dft(data), bins):.3e}")
    print(
        f"Recovery | IDFT={gap(idft(bins), data):.3e}  IFFT={gap(ifft(bins), data):.3e}"
    )
    energy = math.fsum(x**2 for x in centered)
    spectral = math.fsum(abs(z) ** 2 for z in fft(centered)) / len(data)
    print(
        f"Centered energy | time={energy:.2f}  frequency={spectral:.2f}  mean square={energy / len(data):.2f}"
    )
    rng = random.Random(42)
    noisy = [x + rng.gauss(0, 2) for x in centered]
    peaks = sorted(analyze(noisy, RATE)[1:], key=lambda p: -p.amplitude)[:2]
    print(
        "With noise | "
        + "  ".join(f"{p.hz:g} Hz at {p.amplitude:.2f} ms" for p in peaks)
    )


def inspect_sampling() -> None:
    print(
        f"Aliasing | 14 Hz vs 2 Hz cosine at 16 samples/s  gap={gap(tone(14), tone(2)):.3e}"
    )
    off_grid = tone(2.125)
    for name in TAPERS:
        points = analyze(off_grid, RATE, taper=name)
        remote = max(p.amplitude for p in points if abs(p.hz - 2.125) >= 0.75)
        print(f"{name:11} | largest amplitude at least 0.75 Hz away={remote:.6f}")
    padded = analyze(off_grid, RATE, n_fft=256)
    print(
        f"Same 64 samples | grid={padded[1].hz:g} Hz  peak={max(padded, key=lambda p: p.amplitude).hz:g} Hz"
    )


def inspect_order() -> None:
    data = switches()
    reverse = data[::-1]
    original = [abs(z) for z in fft(data)]
    flipped = [abs(z) for z in fft(reverse)]
    print(f"Time reversal | full-record magnitude gap={gap(original, flipped):.3e}")
    for label, values in (("forward", data), ("reverse", reverse)):
        frames = stft(values, 16, 4)
        peaks = [
            max(range(len(row)), key=lambda k: abs(row[k])) * RATE / 16
            for row in frames
        ]
        print(
            f"STFT {label} | {len(frames)} frames  first={peaks[0]:g} Hz  last={peaks[-1]:g} Hz"
        )


def inspect_filter() -> None:
    x, h = [1, 2, 3, 4], [1, 1, 1]
    wrapped = circular_convolution(x, h + [0])
    linear = fft_convolution(x, h)
    print(f"Circular | {[round(v.real) for v in wrapped]}")
    print(
        f"Linear   | {[round(v.real) for v in linear]}  direct gap={gap(linear, direct_convolution(x, h)):.3e}"
    )


if __name__ == "__main__":
    print(
        f"Four samples | {[complex(round(z.real), round(z.imag)) for z in fft([3, 3, 1, 1])]}"
    )
    inspect_trace()
    inspect_sampling()
    inspect_order()
    inspect_filter()
