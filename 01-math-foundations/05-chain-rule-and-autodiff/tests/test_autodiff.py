"""Independent derivatives, shared operands and traversal invariants."""

import math
import unittest

from autodiff import Dual, Value
from network import differentiate, numerical_gradient


class LocalRuleTests(unittest.TestCase):
    def test_addition_and_negation(self):
        self.assertEqual(differentiate(lambda p: 4 + p[0] - p[1], (2, 3)), (3, (1, -1)))
        self.assertEqual(differentiate(lambda p: 3 - p[0], (2,)), (1, (-1,)))

    def test_multiplication(self):
        result = differentiate(lambda p: (p[0] * p[1] + p[2]).relu(), (2, -3, 10))
        self.assertEqual(result, (4, (-3, 2, 1)))

    def test_power_at_two(self):
        self.assertEqual(differentiate(lambda p: p[0] ** 3, (2,)), (8, (12,)))

    def test_zero_power(self):
        self.assertEqual(differentiate(lambda p: p[0] ** 0, (0,)), (1, (0,)))

    def test_division_both_orders(self):
        self.assertEqual(differentiate(lambda p: p[0] / p[1], (4, 2)), (2, (0.5, -1)))
        self.assertEqual(differentiate(lambda p: 3 / p[0], (2,)), (1.5, (-0.75,)))

    def test_relu_convention_at_zero(self):
        for x, expected in [(-3, (0, (0,))), (0, (0, (0,))), (2, (2, (1,)))]:
            self.assertEqual(differentiate(lambda p: p[0].relu(), (x,)), expected)

    def test_tanh_at_zero_and_two(self):
        for x, slope in [(0, 1), (2, 0.07065082485316443)]:
            self.assertAlmostEqual(
                differentiate(lambda p: p[0].tanh(), (x,))[1][0], slope
            )

    def test_exp_log_inverse(self):
        value, slopes = differentiate(lambda p: p[0].exp().log(), (-1.7,))
        self.assertAlmostEqual(value, -1.7)
        self.assertAlmostEqual(slopes[0], 1.0)

    def test_domains(self):
        for x in (-1, 0):
            with self.assertRaises(ValueError):
                Value(x).log()
        for x in (-1, 0):
            with self.assertRaises(ValueError):
                Value(x) ** 0.5
        with self.assertRaises(ZeroDivisionError):
            2 / Value(0)
        with self.assertRaises(ZeroDivisionError):
            Value(1) / 0

    def test_nonfinite_values(self):
        for number in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                Value(number)
            with self.assertRaises(ValueError):
                Value(3).backward(number)
            with self.assertRaises(ValueError):
                Dual(1, number)

    def test_smooth_compositions(self):
        expressions = (
            lambda x: x**3 + 2 * x + 1,
            lambda x: (x**2).tanh(),
            lambda x: (x + 1) / (x**2 + 1),
            lambda x: x.exp() * x,
            lambda x: (x**2 + 1).log(),
            lambda x: (x**3 + 2 * x + 1).tanh(),
            lambda x: (x * x).sin(),
        )
        for expr in expressions:
            for x in (-0.75, 0.5, 1.25):
                with self.subTest(expression=expr, argument=x):

                    def build(p):
                        return expr(p[0])

                    _, slopes = differentiate(build, (x,))
                    central = numerical_gradient(build, (x,))
                    self.assertAlmostEqual(slopes[0], central[0], delta=1e-8)


class GraphTests(unittest.TestCase):
    def test_same_operand_twice(self):
        x = Value(3)
        y = x * x + x
        y.backward()
        self.assertEqual((y.data, x.grad), (12, 7))

    def test_product_zero_keeps_other_input(self):
        self.assertEqual(differentiate(lambda p: p[0] * p[1], (0, 4)), (0, (4, 0)))

    def test_equal_valued_leaves_are_distinct(self):
        a, b = Value(2), Value(2)
        (3 * a - b).backward()
        self.assertEqual((a.grad, b.grad), (3, -1))

    def test_shared_intermediate_waits_for_all_paths(self):
        x = Value(2)
        u = x * x
        out = u + (3 * u + 2) ** 2
        out.backward()
        self.assertEqual(u.grad, 1 + 2 * 14 * 3)
        self.assertEqual(x.grad, 4 * 85)

    def test_dependency_order(self):
        x = Value(2)
        y = x * x
        z = x + y
        out = y * z
        self.assertEqual(out.topological_order(), [x, y, z, out])

    def test_no_cross_call_contamination(self):
        x = Value(2)
        y = (x * x + 1) ** 2
        y.backward()
        self.assertEqual(x.grad, 40)
        y.backward()
        self.assertEqual(x.grad, 40)
        y.backward(seed=-0.5)
        self.assertEqual(x.grad, -20)

    def test_leaf_only_and_unrelated_nodes(self):
        x, y = Value(5), Value(6)
        x.backward(2)
        y.backward()
        self.assertEqual((x.grad, y.grad), (2, 1))

    def test_deep_graph(self):
        x = Value(2)
        y = x
        for _ in range(3000):
            y = y + 1
        y.backward()
        self.assertEqual((y.data, x.grad), (3002, 1))

    def test_forward_data_is_read_only(self):
        with self.assertRaises(AttributeError):
            Value(2).data = 1

    def test_dual_matches_reverse_sine(self):
        x = Dual(2, 1)
        y = (x * x).sin()
        output, slopes = differentiate(lambda p: (p[0] ** 2).sin(), (2,))
        self.assertAlmostEqual(y.data, output)
        self.assertAlmostEqual(y.tangent, slopes[0])
        self.assertAlmostEqual(y.tangent, 4 * math.cos(4))

    def test_dual_composition(self):
        x = Dual(-0.3, 2)
        output = (2 + x * 3).tanh()
        self.assertAlmostEqual(output.tangent, 6 * (1 - math.tanh(1.1) ** 2))
