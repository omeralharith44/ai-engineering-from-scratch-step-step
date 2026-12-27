import cmath
import math
import random
import unittest

from fourier import (
    circular_convolution,
    dft,
    direct_convolution,
    fft,
    fft_convolution,
    idft,
    ifft,
)
from main import gap


class FourierTests(unittest.TestCase):
    def test_hand_calculation(self):
        for transform in (dft, fft):
            self.assertLess(gap(transform([3, 3, 1, 1]), [8, 2 - 2j, 0, 2 + 2j]), 1e-12)

    def test_inverse_by_hand(self):
        for inverse in (idft, ifft):
            self.assertLess(gap(inverse([8, 2 - 2j, 0, 2 + 2j]), [3, 3, 1, 1]), 1e-12)

    def test_empty(self):
        for transform in (dft, fft, idft, ifft):
            with self.assertRaises(ValueError):
                transform([])

    def test_finite_only(self):
        for value in (math.inf, math.nan, complex(0, -math.inf)):
            for transform in (dft, fft, idft, ifft):
                with self.assertRaises(ValueError):
                    transform([1, value])

    def test_singleton(self):
        for transform in (dft, fft, idft, ifft):
            self.assertEqual(transform([2 + 4j]), [2 + 4j])

    def test_constant(self):
        self.assertLess(gap(fft([2] * 7), [14] + [0] * 6), 1e-12)

    def test_impulse(self):
        self.assertEqual(fft([1] + [0] * 15), [1] * 16)

    def test_negative_rotation(self):
        self.assertLess(gap(fft([0, 1, 0, 0]), [1, -1j, -1, 1j]), 1e-12)

    def test_one_complex_frequency(self):
        data = [cmath.exp(1j * math.tau * 3 * n / 16) for n in range(16)]
        self.assertLess(gap(fft(data), [0] * 3 + [16] + [0] * 12), 1e-12)

    def test_random_complex_lengths(self):
        rng = random.Random(17)
        for size in (2, 3, 5, 6, 10, 12, 15, 23, 32, 64, 128):
            with self.subTest(size=size):
                x = [complex(rng.random(), rng.random()) for _ in range(size)]
                self.assertLess(gap(fft(x), dft(x)), 1e-11)
                self.assertLess(gap(ifft(x), idft(x)), 1e-12)
                self.assertLess(gap(ifft(fft(x)), x), 1e-12)

    def test_linear_combination(self):
        x, y = [2, 4, 6, 8], [3, 1j, 2, 2j]

        def combine(a: list[complex], b: list[complex]) -> list[complex]:
            return [2 * u - 1j * v for u, v in zip(a, b, strict=True)]

        self.assertLess(gap(fft(combine(x, y)), combine(fft(x), fft(y))), 1e-12)

    def test_conjugate_symmetry(self):
        for size in (9, 16):
            bins = fft([n**2 for n in range(size)])
            for k, z in enumerate(bins):
                self.assertLess(abs(z.conjugate() - bins[-k]), 1e-11)

    def test_circular_shift(self):
        x = [5, 7, 4, 0, 1, 3]
        shifted = fft(x[-2:] + x[:-2])
        expected = [
            v * cmath.exp(-1j * math.tau * k * 2 / len(x)) for k, v in enumerate(fft(x))
        ]
        self.assertLess(gap(shifted, expected), 1e-12)

    def test_frequency_shift(self):
        x = [2, 5, 1, 9, 3]
        shifted = [v * cmath.exp(1j * math.tau * n / len(x)) for n, v in enumerate(x)]
        bins = fft(x)
        self.assertLess(gap(fft(shifted), bins[-1:] + bins[:-1]), 1e-12)

    def test_product_in_time(self):
        x, y = [1, 2, 3, 4], [4, 3, 2, 1]
        product = fft([a * b for a, b in zip(x, y, strict=True)])
        by_bins = [v / len(x) for v in circular_convolution(fft(x), fft(y))]
        self.assertLess(gap(product, by_bins), 1e-12)

    def test_parseval(self):
        x = [2 + 5j, 2 - 3j, 5, 0, 2j, 8j]
        self.assertAlmostEqual(
            sum(abs(v) ** 2 for v in x), sum(abs(z) ** 2 for z in fft(x)) / len(x)
        )


class ConvolutionTests(unittest.TestCase):
    def test_short_period_wraps(self):
        wrapped = circular_convolution([1, 2, 3, 4], [1, 1, 1, 0])
        self.assertLess(gap(wrapped, [8, 7, 6, 9]), 1e-12)

    def test_period_mismatch(self):
        with self.assertRaises(ValueError):
            circular_convolution([2, 3], [1])

    def test_empty_operand(self):
        for method in (direct_convolution, fft_convolution, circular_convolution):
            for x, y in (([], [1]), ([1], []), ([], [])):
                with self.assertRaises(ValueError):
                    method(x, y)

    def test_circular_direct_formula(self):
        x, h = [1, 2, 3, 4, 5], [2, 1, 3, 0, 0]
        expected = [sum(w * x[(n - i) % 5] for i, w in enumerate(h)) for n in range(5)]
        self.assertLess(gap(circular_convolution(x, h), expected), 1e-12)

    def test_exact_padding(self):
        result = circular_convolution([1, 2, 3, 4, 0, 0], [1, 1, 1, 0, 0, 0])
        self.assertLess(gap(result, [1, 3, 6, 9, 7, 4]), 1e-12)

    def test_trim_to_full_length(self):
        for method in (direct_convolution, fft_convolution):
            self.assertLess(
                gap(method([1, 2, 3, 4], [1, 1, 1]), [1, 3, 6, 9, 7, 4]), 1e-12
            )

    def test_direction(self):
        self.assertLess(gap(fft_convolution([1, 2, 3], [1, -1]), [1, 1, 1, -3]), 1e-12)

    def test_complex_convolution(self):
        for x, h in (
            ([1j], [2j]),
            ([3 + 2j, 1j], [1, 3j, 5, 2, 1j]),
            ([0, 0], [0, 0, 0]),
        ):
            self.assertLess(gap(fft_convolution(x, h), direct_convolution(x, h)), 1e-12)

    def test_inputs_unchanged(self):
        x, h = [2, 3, 1], [0, 1]
        fft_convolution(x, h)
        self.assertEqual((x, h), ([2, 3, 1], [0, 1]))
