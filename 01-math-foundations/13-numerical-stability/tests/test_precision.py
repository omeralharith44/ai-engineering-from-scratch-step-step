"""Format boundaries, sums, variance and scaled FP16 gradient storage."""

import math
import unittest
from itertools import repeat

from precision import (
    ScaleState,
    accumulate,
    bf16,
    fp16,
    fp32,
    magnitudes,
    round_trip,
    unit_gap,
    variance,
)


class PrecisionTests(unittest.TestCase):
    def test_gaps_and_ties(self):
        for cast, bits in ((fp16, 10), (bf16, 7), (fp32, 23), (float, 52)):
            gap = 2.0**-bits
            with self.subTest(cast=cast):
                self.assertEqual(unit_gap(cast), (gap, gap / 2))
                self.assertEqual(cast(1 + gap), 1 + gap)
                self.assertEqual(cast(1 + gap / 2), 1.0)

    def test_bfloat_even_on_both_sides(self):
        for s in (-1, 1):
            self.assertEqual(bf16(s * (1 + 1 / 256)), s)
            self.assertEqual(bf16(s * (1 + 3 / 256)), s * (1 + 2 / 128))

    def test_bfloat_finite_range(self):
        self.assertEqual(bf16(100000), 99840)
        self.assertEqual(bf16(1e39), math.inf)
        self.assertEqual(bf16(-math.inf), -math.inf)
        self.assertTrue(math.isnan(bf16(math.nan)))

    def test_half_limits_for_float_and_int(self):
        self.assertEqual(fp16(65504), 65504)
        for x in (65520, 100000, 100000.0):
            self.assertEqual(fp16(x), math.inf)
            self.assertEqual(fp16(-x), -math.inf)

    def test_subnormal_and_signed_zero(self):
        self.assertEqual(fp16(2**-24), 2**-24)
        self.assertEqual(fp16(2**-25), 0.0)
        self.assertEqual(fp16(0.75 * 2**-24), 2**-24)
        self.assertEqual(math.copysign(1.0, fp16(-1e-10)), -1.0)

    def test_float32_integer_spacing(self):
        self.assertEqual(fp32(2**24 + 1), 2**24)
        self.assertEqual(fp32(2**24 + 2), 2**24 + 2)

    def test_rounding_lost_by_subtraction(self):
        difference = fp32(1.0000001) - fp32(1.0)
        self.assertEqual(difference, 2**-23)
        self.assertGreater(abs(difference / 1e-7 - 1), 0.19)

    def test_compensation(self):
        plain = accumulate(repeat(1e-7, 10000), fp32, compensate=False)
        improved = accumulate(repeat(1e-7, 10000), fp32, compensate=True)
        self.assertLess(abs(improved - 0.001), abs(plain - 0.001))
        self.assertEqual(accumulate([], float, compensate=True), 0.0)

    def test_order(self):
        a, b, c = 1e16, -1e16, 1.0
        self.assertEqual((a + b) + c, 1)
        self.assertEqual(a + (b + c), 0)

    def test_raw_variance(self):
        raw, online = variance([1000000, 1000001, 1000002], fp32)
        self.assertEqual(raw, -65536)
        self.assertAlmostEqual(online, 2 / 3, places=7)

    def test_irreversible_cast(self):
        data = [10**8 + i for i in range(3)]
        self.assertEqual(variance(data, fp32)[1], 0)
        self.assertEqual(variance(data, float)[1], 2 / 3)
        self.assertAlmostEqual(variance((x - data[0] for x in data), fp32)[1], 2 / 3)

    def test_population_boundary(self):
        self.assertEqual(variance([2.0], float), (0, 0))
        self.assertEqual(variance([-2, 0, 2], float), (8 / 3, 8 / 3))
        with self.assertRaises(ValueError):
            variance([], float)


class ScalingTests(unittest.TestCase):
    def test_scale_before_cast(self):
        self.assertEqual(round_trip(1e-8, 1.0), 0.0)
        self.assertTrue(math.isclose(round_trip(1e-8, 1024), 1e-8, rel_tol=0.003))
        self.assertEqual(fp16(1e-8) * 1024.0, 0.0)

    def test_gradient_distribution(self):
        values = magnitudes(1000)
        self.assertEqual(values, magnitudes(1000))
        self.assertTrue(any(round_trip(x, 1) == 0 for x in values))
        self.assertTrue(all(round_trip(x, 1024) > 0 for x in values))

    def test_overflow_skips_whole_update(self):
        old = ScaleState(good_steps=1)
        state, values = old.step((0.01, 80.0))
        self.assertIsNone(values)
        self.assertEqual(state, ScaleState(512, 0))
        self.assertEqual(old.scale, 1024)

    def test_growth(self):
        state, values = ScaleState(512).step((-80.0, 0.0, 80.0))
        self.assertEqual(values, (-80.0, 0.0, 80.0))
        self.assertEqual(state.good_steps, 1)
        state, _ = state.step((1e-8,))
        self.assertEqual(state, ScaleState())

    def test_bad_scale(self):
        for value in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                round_trip(1.0, value)
            with self.assertRaises(ValueError):
                ScaleState(value)

    def test_bad_state_and_input(self):
        for kwargs in ({"good_steps": 2}, {"interval": 0}, {"interval": 1.25}):
            with self.assertRaises(ValueError):
                ScaleState(**kwargs)
        for values in ((), (1.0, math.nan), (math.inf,)):
            with self.assertRaises(ValueError):
                ScaleState().step(values)
