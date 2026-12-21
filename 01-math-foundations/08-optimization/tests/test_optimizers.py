"""Check the arithmetic of the four update rules without a framework."""

import math
import unittest

from optimizers import State, adam, gd, momentum, rmsprop


class UpdateTests(unittest.TestCase):
    def test_gd_updates_coordinates_together(self):
        start = State((1.0, 4.0))
        updated = gd(start, (-10.0, -4.0), 0.05)
        self.assertEqual(updated, State((1.5, 4.2), 1))
        self.assertEqual(start, State((1.0, 4.0)))

    def test_zero_momentum_matches_gd(self):
        state = State((2.0,))
        for g in ((4.0,), (-2.0,), (0.0,)):
            expected = gd(state, g, 0.05)
            state = momentum(state, g, 0.05, beta=0)
            self.assertEqual(state.weights, expected.weights)

    def test_momentum_keeps_history(self):
        first = momentum(State((2.0,)), (4.0,), 0.1)
        second = momentum(first, (2.0,), 0.1)
        self.assertAlmostEqual(first.weights[0], 1.6)
        self.assertAlmostEqual(second.first[0], 5.6)
        self.assertAlmostEqual(second.weights[0], 1.04)

    def test_momentum_can_move_at_zero_gradient(self):
        first = momentum(State((0.0,)), (1.0,), 1.0)
        self.assertAlmostEqual(momentum(first, (0.0,), 1.0).weights[0], -1.9)

    def test_rmsprop_rescales_each_coordinate(self):
        result = rmsprop(State((0.0, 0.0)), (2.0, -20.0), 0.01)
        self.assertAlmostEqual(result.second[0], 0.04)
        self.assertAlmostEqual(result.second[1], 4.0)
        self.assertAlmostEqual(result.weights[0], -0.1)
        self.assertAlmostEqual(result.weights[1], 0.1)

    def test_rmsprop_epsilon_outside_root(self):
        result = rmsprop(State((0.0,)), (2.0,), 1.0, decay=0, epsilon=1)
        self.assertAlmostEqual(result.weights[0], -2 / 3)

    def test_adam_bias_correction(self):
        result = adam(State((2.0,)), (4.0,), 0.1)
        self.assertAlmostEqual(result.first[0], 0.4)
        self.assertAlmostEqual(result.second[0], 0.016)
        self.assertAlmostEqual(result.weights[0], 1.9)
        self.assertEqual(result.step, 1)

    def test_adam_second_update(self):
        first = adam(State((2.0,)), (4.0,), 0.1)
        second = adam(first, (2.0,), 0.1)
        self.assertAlmostEqual(second.first[0], 0.56)
        self.assertAlmostEqual(second.second[0], 0.019984)
        direction = (0.56 / 0.19) / (math.sqrt(0.019984 / 0.001999) + 1e-8)
        self.assertAlmostEqual(second.weights[0], first.weights[0] - 0.1 * direction)

    def test_adam_constant_gradient(self):
        state = State((0.0,))
        for _ in range(10):
            state = adam(state, (-3.0,), 0.01)
        self.assertAlmostEqual(state.weights[0], 0.1)

    def test_cold_zero_gradient(self):
        for update in (gd, momentum, rmsprop, adam):
            self.assertEqual(update(State((2.0,)), (0.0,), 0.1).weights, (2.0,))

    def test_zero_rate_keeps_weights_but_advances_memory(self):
        state = adam(State((2.0,)), (3.0,), 0)
        self.assertEqual(state.weights, (2.0,))
        self.assertGreater(state.first[0], 0)
        self.assertEqual(state.step, 1)

    def test_invalid_coefficients(self):
        for k in (-0.1, 1, math.nan):
            for op, kwargs in (
                (momentum, {"beta": k}),
                (rmsprop, {"decay": k}),
                (adam, {"beta1": k}),
                (adam, {"beta2": k}),
            ):
                with self.assertRaises(ValueError):
                    op(State((1.0,)), (0.0,), 0.01, **kwargs)
        for op in (adam, rmsprop):
            for eps in (0, -1, math.inf):
                with self.assertRaises(ValueError):
                    op(State((1.0,)), (1.0,), 0.01, epsilon=eps)

    def test_reject_shapes_and_bad_rates(self):
        for op in (gd, momentum, rmsprop, adam):
            for w, g, r in (
                ((), (), 0.1),
                ((1, 2), (1,), 0.1),
                ((1,), (1,), -0.1),
                ((1,), (1,), math.nan),
            ):
                with self.assertRaises(ValueError):
                    op(State(w), g, r)

    def test_nonfinite_gradient(self):
        for op in (gd, momentum, rmsprop, adam):
            with self.assertRaises(FloatingPointError):
                op(State((0.0,)), (math.nan,), 0.01)
