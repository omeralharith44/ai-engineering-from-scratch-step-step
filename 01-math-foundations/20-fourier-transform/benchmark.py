"""Measure both pure Python algorithms on the same warmed input."""

from random import Random
from statistics import median
from timeit import repeat

from fourier import dft, fft
from main import gap


def measure() -> list[tuple[int, float, float, float]]:
    rng = Random(7)
    rows = []
    for size in (256, 512, 1024, 2048):
        data = [rng.uniform(-1, 1) for _ in range(size)]
        error = gap(dft(data), fft(data))
        if error > 1e-10:
            raise ArithmeticError("Transform mismatch before timing.")
        direct = 1000 * median(repeat(lambda: dft(data), number=1, repeat=5))
        fast = 1000 * median(repeat(lambda: fft(data), number=1, repeat=5))
        rows.append((size, direct, fast, direct / fast))
    return rows


if __name__ == "__main__":
    print("N      DFT_ms    FFT_ms    ratio")
    for n, slow_ms, fast_ms, ratio in measure():
        print(f"{n:4}  {slow_ms:8.3f}  {fast_ms:8.3f}  {ratio:6.1f}x")
