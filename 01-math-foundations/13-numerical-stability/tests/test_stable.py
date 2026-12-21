"""Probability, loss, normalization and clipping edge cases."""

import math
import sys
import unittest

from precision import fp32
from stable import (
    binary_loss,
    checked,
    clip,
    cross_entropy,
    layer_norm,
    log_softmax,
    logsumexp,
    sigmoid,
    softmax,
)


class LossTests(unittest.TestCase):
    def test_partial_underflow_hides_in_a_finite_row(self):
        scores = (-105.0, -104.0, -103.0)
        raw = tuple(fp32(math.exp(x)) for x in scores)
        self.assertEqual(tuple(x / sum(raw) for x in raw), (0.0, 0.0, 1.0))
        self.assertEqual(softmax(scores), softmax((0.0, 1.0, 2.0)))
        self.assertAlmostEqual(softmax(scores)[-1], 0.6652409557748218)

    def test_safe_direct(self):
        row = (0, 1, 2)
        denominator = math.fsum(map(math.exp, row))
        for p, x in zip(softmax(row), row, strict=True):
            self.assertAlmostEqual(p, math.exp(x) / denominator)
        self.assertAlmostEqual(logsumexp(row), math.log(denominator))

    def test_shift_invariance(self):
        for constant in (1000, -1000, 10**8):
            shifted = [x + constant for x in range(3)]
            self.assertEqual(softmax(shifted), softmax(range(3)))
            self.assertAlmostEqual(sum(softmax(shifted)), 1.0)
            self.assertEqual(cross_entropy(shifted, 0), cross_entropy(range(3), 0))

    def test_equal_large_negative(self):
        row = [-1000.0] * 3
        self.assertAlmostEqual(logsumexp(row), -1000.0 + math.log(3))
        self.assertAlmostEqual(cross_entropy(row, 2), math.log(3))

    def test_dominant_score(self):
        self.assertEqual(logsumexp([1000.0, 0.0, -1000.0]), 1000)
        self.assertEqual(softmax([1000.0, 0.0, -1000.0]), (1.0, 0.0, 0.0))

    def test_tiny_tail(self):
        loss = cross_entropy([50.0, 0.0, 0.0], 0)
        self.assertGreater(loss, 0)
        self.assertTrue(math.isclose(loss, 2 * math.exp(-50), rel_tol=1e-14))

    def test_extreme_target(self):
        row = (1000.0, -1000.0)
        self.assertEqual(softmax(row)[1], 0.0)
        self.assertEqual(log_softmax(row)[1], -2000.0)
        self.assertEqual(cross_entropy(row, 1), 2000.0)

    def test_correction_lost_on_addition(self):
        row = (1e16, 1e16)
        self.assertEqual(logsumexp(row) - 1e16, 0.0)
        self.assertEqual(cross_entropy(row, 0), math.log(2))
        self.assertEqual(softmax(row), (0.5, 0.5))

    def test_unrepresentable_loss(self):
        m = sys.float_info.max
        self.assertEqual(softmax([m, -m]), (1.0, 0.0))
        self.assertEqual(cross_entropy([m, -m], 0), 0.0)
        with self.assertRaises(FloatingPointError):
            cross_entropy([m, -m], 1)
        with self.assertRaises(FloatingPointError):
            log_softmax([m, -m])

    def test_single_and_empty(self):
        self.assertEqual(cross_entropy([17.0], 0), 0.0)
        self.assertEqual(softmax([17.0]), (1.0,))
        for op in (softmax, logsumexp, log_softmax):
            with self.assertRaises(ValueError):
                op([])

    def test_invalid_class(self):
        for label in (-1, 2, True, 1.0):
            with self.assertRaises(ValueError):
                cross_entropy([1, 2], label)

    def test_bad_logits(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaisesRegex(FloatingPointError, r"logits\[1\]"):
                softmax([2.0, bad])

    def test_sigmoid_branches(self):
        for v in (1.0, 5.0, 1000.0):
            self.assertAlmostEqual(sigmoid(-v) + sigmoid(v), 1.0)
        self.assertEqual(sigmoid(0), 0.5)
        self.assertEqual(sigmoid(-1000), 0.0)

    def test_binary_with_logits(self):
        for x in (-1000, -2, 0, 2, 1000):
            for y in (0, 1):
                self.assertAlmostEqual(binary_loss(x, y), cross_entropy((0.0, x), y))
        self.assertGreater(binary_loss(50.0, 1), 0.0)
        with self.assertRaises(ValueError):
            binary_loss(1.0, 2)


class GuardTests(unittest.TestCase):
    def test_first_failure(self):
        with self.assertRaisesRegex(FloatingPointError, r"update\[1\] is inf"):
            checked("update", [1.0, math.inf, math.nan])

    def test_value_and_norm(self):
        self.assertEqual(clip((3, 4), 2, by_norm=False), (2, 2))
        self.assertEqual(clip((3, 4), 2, by_norm=True), (1.2, 1.6))
        self.assertEqual(clip((-3, 4), 5, by_norm=True), (-3, 4))

    def test_zero_gradient(self):
        self.assertEqual(clip([0, 0], 1, by_norm=True), (0, 0))

    def test_large_finite_gradient(self):
        m = sys.float_info.max
        result = clip((m, -m), 1, by_norm=True)
        self.assertAlmostEqual(math.hypot(*result), 1.0)
        self.assertAlmostEqual(result[0], -result[1])

    def test_no_hiding_invalid_gradients(self):
        for mode in (True, False):
            with self.assertRaises(FloatingPointError):
                clip((0.0, math.inf), 1, by_norm=mode)
            with self.assertRaises(ValueError):
                clip((1.0, 2.0), 0, by_norm=mode)

    def test_constant_features(self):
        self.assertEqual(layer_norm([5] * 3), (0, 0, 0))
        self.assertEqual(layer_norm([0.0], gain=2, bias=3), (3,))

    def test_feature_scales(self):
        y = layer_norm([-1.0, 1.0], eps=3, gain=2, bias=1)
        self.assertAlmostEqual(y[0], 0)
        self.assertAlmostEqual(y[1], 2)
        self.assertEqual(layer_norm([1e300, -1e300]), (1.0, -1.0))

    def test_bad_epsilon(self):
        for eps in (0, -1):
            with self.assertRaises(ValueError):
                layer_norm([2.0, 2.0], eps=eps)
