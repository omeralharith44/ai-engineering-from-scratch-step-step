"""Check output meaning independently of shape or batch position."""

import random
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO

from algebra import Matrix, Vector
from compare import check_numpy, check_torch
from main import BIAS, WEIGHTS, WINDOWS, affine, dense, single_window, two_layers


class LayerTests(unittest.TestCase):
    def test_raw_shifted_and_rectified(self) -> None:
        self.assertEqual(WINDOWS @ WEIGHTS.T, Matrix([[7, 2], [7, 11]]))
        self.assertEqual(affine(WINDOWS, WEIGHTS, BIAS), Matrix([[2, -1], [2, 8]]))
        self.assertEqual(dense(WINDOWS, WEIGHTS, BIAS), Matrix([[2, 0], [2, 8]]))

    def test_relu_boundary(self) -> None:
        self.assertEqual(Matrix([[-1, 0, 1]]).relu(), Matrix([[0, 0, 1]]))

    def test_wrong_axis_passes_shape_check(self) -> None:
        correct = dense(WINDOWS, WEIGHTS, BIAS)
        wrong = (WINDOWS @ WEIGHTS.T + BIAS.T).relu()
        self.assertEqual(wrong.shape, correct.shape)
        self.assertEqual(wrong, Matrix([[2, 0], [4, 8]]))
        self.assertEqual(wrong.data[0], correct.data[0])
        self.assertNotEqual(wrong.data[1], correct.data[1])

    def test_bias_guard_checks_order_and_width(self) -> None:
        for bias in (BIAS.T, Matrix([[1]]), WINDOWS, Matrix([[1, 2, 3]])):
            with self.assertRaisesRegex(ValueError, "one bias row"):
                dense(WINDOWS, WEIGHTS, bias)

    def test_one_row_stays_one_row(self) -> None:
        single = Matrix([[6, 1]])
        self.assertEqual(dense(single, WEIGHTS, BIAS), Matrix([[2, 8]]))
        self.assertEqual((single @ WEIGHTS.T + BIAS.T).shape, (2, 2))

    def test_batch_matches_individual_columns(self) -> None:
        inputs = Matrix([[3, 4], [6, 1], [0, 0], [5, 5], [4, 8]])
        actual = dense(inputs, WEIGHTS, BIAS)
        for x, y in zip(inputs.data, actual.data, strict=True):
            self.assertEqual(single_window(Vector(x)), Vector(y).column())

    def test_permuting_inputs_only_permutes_outputs(self) -> None:
        reversed_batch = Matrix(reversed(WINDOWS.data))
        original = dense(WINDOWS, WEIGHTS, BIAS)
        self.assertEqual(
            dense(reversed_batch, WEIGHTS, BIAS), Matrix(reversed(original.data))
        )
        wrong = (reversed_batch @ WEIGHTS.T + BIAS.T).relu()
        self.assertEqual(wrong.data[0], (2, 6))

    def test_different_inputs_can_merge_after_relu(self) -> None:
        inputs = Matrix([[3, 4], [2, 5]])
        before = affine(inputs, WEIGHTS, BIAS)
        self.assertNotEqual(*before.data)
        self.assertEqual(*before.relu().data)

    def test_seeded_two_layer_pass(self) -> None:
        original_state = random.getstate()
        x, h, y = two_layers(42)
        self.assertEqual((x.shape, h.shape, y.shape), ((3, 1), (4, 1), (2, 1)))
        self.assertEqual((x, h, y), two_layers(42))
        self.assertTrue(all(row[0] >= 0 for row in h.data))
        self.assertLess(y.data[0][0], 0)
        self.assertGreater(y.data[1][0], 0)
        self.assertEqual(two_layers(7)[1], Matrix.zeros(4, 1))
        self.assertEqual(two_layers(7)[2], Matrix.zeros(2, 1))
        self.assertEqual(random.getstate(), original_state)

    @unittest.skipUnless(find_spec("numpy"), "NumPy comparison is optional")
    def test_numpy(self) -> None:
        with redirect_stdout(StringIO()):
            check_numpy()

    @unittest.skipUnless(find_spec("torch"), "PyTorch comparison is optional")
    def test_torch(self) -> None:
        with redirect_stdout(StringIO()):
            check_torch()
