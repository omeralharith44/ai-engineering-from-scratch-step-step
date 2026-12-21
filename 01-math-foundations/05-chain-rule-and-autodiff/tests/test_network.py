"""Trace individual path contributions and verify the complete training loop."""

import math
import unittest
from random import getstate

from autodiff import Dual, Value
from network import (
    MLP,
    RATE,
    XOR,
    Neuron,
    differentiate,
    initial_parameters,
    line_loss,
    numerical_gradient,
    predict,
    train,
    xor_loss,
)


class LineTests(unittest.TestCase):
    def test_mean_gradient(self):
        loss, grad = differentiate(lambda p: line_loss(*p), (1.0, 4.0))
        self.assertEqual((loss, grad), (5, (-10, -4)))
        self.assertAlmostEqual(line_loss(Value(1.5), Value(4.2)).data, 0.89)

    def test_one_branch_at_a_time(self):
        for x, y, expected in ((1, 6, (-1, -1)), (3, 10, (-9, -3))):
            _, grad = differentiate(lambda p: (p[0] * x + p[1] - y) ** 2 / 2, (1, 4))
            self.assertEqual(grad, expected)

    def test_individual_seeds_and_direction(self):
        for dw, db in ((1, 0), (0, 1), (2, -3), (0, 0)):
            total = line_loss(Dual(1, dw), Dual(4, db))
            self.assertEqual((total.data, total.tangent), (5, -10 * dw - 4 * db))

    def test_exact_fit(self):
        self.assertEqual(differentiate(lambda p: line_loss(*p), (2, 4)), (0, (0, 0)))

    def test_graph_break_preserves_the_loss(self):
        value, grad = differentiate(lambda p: line_loss(Value(p[0].data), p[1]), (1, 4))
        self.assertEqual(value, 5)
        self.assertEqual(grad, (0, -4))

    def test_finite_difference_rejects_bad_probes(self):
        for h in (0, -1, 1e-30, math.nan, math.inf):
            with self.assertRaises(ValueError):
                numerical_gradient(lambda p: p[0] ** 2, (2,), h)

    def test_relu_all_five_inputs(self):
        for bias, slopes in ((0.1, (0, 0, 0, 0, 0)), (2.5, (3, 2, 0.5, -1.5, 1))):
            _, grad = differentiate(
                lambda p: (p[0] * p[2] + p[1] * p[3] + p[4]).relu(),
                (0.5, -1.5, 3, 2, bias),
            )
            self.assertEqual(grad, slopes)


class NetworkTests(unittest.TestCase):
    def test_seed_is_local(self):
        before = getstate()
        a = initial_parameters()
        self.assertEqual(a, initial_parameters(42))
        self.assertNotEqual(a, initial_parameters(1))
        self.assertEqual(getstate(), before)

    def test_parameter_and_input_shapes(self):
        start = initial_parameters()
        self.assertEqual(len(start), 17)
        for size in (16, 18):
            with self.assertRaises(ValueError):
                MLP.from_nodes(tuple(Value(0) for _ in range(size)))
        unit = Neuron((Value(1), Value(2)), Value(0))
        with self.assertRaises(ValueError):
            unit((1,))

    def test_network_gradient_at_two_points(self):
        for state in train(10):
            if state.step in (0, 10):
                numeric = numerical_gradient(xor_loss, state.parameters)
                for g, expected in zip(state.gradient, numeric, strict=True):
                    self.assertAlmostEqual(g, expected, delta=1e-8)

    def test_loss_matches_displayed_parameters(self):
        for state in train(4):
            scores = predict(state.parameters)
            expected = (
                sum((s - y) ** 2 for s, (_, y) in zip(scores, XOR, strict=True)) / 4
            )
            self.assertAlmostEqual(expected, state.loss)

    def test_step_uses_all_old_slopes(self):
        before, after = train(1)
        for v, g, new in zip(
            before.parameters, before.gradient, after.parameters, strict=True
        ):
            self.assertAlmostEqual(v - RATE * g, new)

    def test_mean_and_sum_updates(self):
        point = initial_parameters()
        _, summed = differentiate(lambda p: xor_loss(p) * 4, point)
        _, mean = differentiate(xor_loss, point)
        for sg, mg in zip(summed, mean, strict=True):
            self.assertAlmostEqual(0.05 * sg, RATE * mg)

    def test_training_budget(self):
        self.assertEqual(len(list(train(0))), 1)
        for bad in (train(-1), train(rate=0.0), train(rate=math.inf)):
            with self.assertRaises(ValueError):
                next(bad)

    def test_all_four_truth_table_rows(self):
        states = list(train())
        self.assertEqual(len(states), 101)
        self.assertLess(states[-1].loss, 0.05)
        self.assertLess(states[-1].loss, states[0].loss)
        for score, (_, label) in zip(predict(states[-1].parameters), XOR, strict=True):
            self.assertGreater(score * label, 0)
