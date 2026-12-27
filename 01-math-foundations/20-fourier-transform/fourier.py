"""Small complex transforms and two ways to convolve finite sequences."""

from cmath import exp, isfinite
from collections.abc import Sequence
from math import tau


def _samples(values: Sequence[complex]) -> list[complex]:
    data = [complex(v) for v in values]
    if not data or not all(map(isfinite, data)):
        raise ValueError("Expected a nonempty sequence of finite samples.")
    return data


def _direct(data: list[complex], direction: int) -> list[complex]:
    size = len(data)
    roots = [exp(direction * 1j * tau * j / size) for j in range(size)]
    return [
        sum((value * roots[(k * n) % size] for n, value in enumerate(data)), 0j)
        for k in range(size)
    ]


def dft(values: Sequence[complex]) -> list[complex]:
    """Evaluate the defining sum with a table of clockwise rotations."""
    return _direct(_samples(values), -1)


def idft(bins: Sequence[complex]) -> list[complex]:
    """Independent inverse using counterclockwise rotations."""
    data = _samples(bins)
    return [v / len(data) for v in _direct(data, 1)]


def _split(data: list[complex]) -> list[complex]:
    size = len(data)
    if size == 1:
        return data
    if size % 2:
        return _direct(data, -1)

    even = _split(data[::2])
    odd = _split(data[1::2])
    half = size // 2
    result = [0j] * size
    for k in range(half):
        turn = exp(-1j * tau * k / size)
        rotated = turn * odd[k]
        result[k] = even[k] + rotated
        result[k + half] = even[k] - rotated
    return result


def fft(values: Sequence[complex]) -> list[complex]:
    """Radix-2 FFT with a direct fallback for odd subproblems."""
    return _split(_samples(values))


def ifft(bins: Sequence[complex]) -> list[complex]:
    """Reverse the rotations by conjugation and normalize once."""
    data = _samples(bins)
    forward = _split([v.conjugate() for v in data])
    return [v.conjugate() / len(data) for v in forward]


def direct_convolution(
    signal: Sequence[complex], kernel: Sequence[complex]
) -> list[complex]:
    """Add a scaled copy of the kernel at each sample location."""
    x, h = _samples(signal), _samples(kernel)
    result = [0j] * (len(x) + len(h) - 1)
    for i, value in enumerate(x):
        for j, weight in enumerate(h):
            result[i + j] += value * weight
    return result


def circular_convolution(
    signal: Sequence[complex], kernel: Sequence[complex]
) -> list[complex]:
    """Both operands describe one period of the same length."""
    if len(signal) != len(kernel):
        raise ValueError("Circular inputs must have the same period.")
    return ifft([a * b for a, b in zip(fft(signal), fft(kernel), strict=True)])


def fft_convolution(
    signal: Sequence[complex], kernel: Sequence[complex]
) -> list[complex]:
    """Pad for full linear convolution, then trim only the unused suffix."""
    x, h = _samples(signal), _samples(kernel)
    length = len(x) + len(h) - 1
    size = 1 << (length - 1).bit_length()
    x.extend([0j] * (size - len(x)))
    h.extend([0j] * (size - len(h)))
    return circular_convolution(x, h)[:length]
