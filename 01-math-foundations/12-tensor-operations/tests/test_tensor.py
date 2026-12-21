"""Storage contracts and silent axis errors."""

import math
import unittest
from itertools import permutations

from tensor import Tensor, broadcast_shape, indices, tensor


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.x = Tensor(range(1, 7), (2, 3))

    def test_scalar(self):
        x = tensor(7)
        self.assertEqual((x.rank, x.shape, x.strides, x.size, x[()]), (0, (), (), 1, 7))
        self.assertEqual(x.flatten().shape, (1,))

    def test_nested(self):
        x = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        self.assertEqual((x.shape, x.strides, x[1, 0, 1]), ((2, 2, 2), (4, 2, 1), 6))

    def test_empty(self):
        x = tensor([[], []])
        self.assertEqual((x.shape, x.size, list(x.values())), ((2, 0), 0, []))
        self.assertEqual(x.reshape((-1, 3)).shape, (0, 3))

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            tensor([[1, 2], [3]])
        with self.assertRaises(TypeError):
            tensor(["bad"])
        with self.assertRaises(ValueError):
            Tensor([1, 2], (1,))

    def test_invalid_shapes(self):
        for shape in ((True,), (1.0,), (-1,), [1]):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                Tensor([0], shape)

    def test_offsets(self):
        x = Tensor(range(24), (2, 3, 4))
        self.assertEqual(x.strides, (12, 4, 1))
        self.assertEqual(x.offset((1, 2, 3)), 23)
        self.assertEqual(x[-1, -2, 0], 16)
        self.assertEqual(x[-2, -3, -4], 0)

    def test_index_bounds(self):
        for index in ((2, 0), (-3, 0), (0,), (), (1, 2, 0), (0, True)):
            with self.subTest(index=index), self.assertRaises(IndexError):
                self.x[index]
        with self.assertRaises(IndexError):
            tensor([])[0]

    def test_reshape_round_trip(self):
        x = Tensor(range(24), (2, 3, 4))
        for shape in ((6, 4), (-1,), (2, 3, 4)):
            y = x.reshape(shape)
            self.assertIs(y.storage, x.storage)
            self.assertEqual(list(y.values()), list(range(24)))
            x = y
        self.assertEqual(x.shape, (2, 3, 4))

    def test_bad_inference(self):
        for shape in ((-1, -1), (5, -1), (4, 2), (-2, 3), (True, 6)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.x.reshape(shape)
        with self.assertRaises(ValueError):
            tensor([]).reshape((0, -1))

    def test_reshape_is_not_transpose(self):
        a, b = self.x.reshape((3, 2)), self.x.transpose(0, 1)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual((a[1, 0], b[1, 0]), (3, 2))
        self.assertIs(a.storage, b.storage)

    def test_flatten_transposed(self):
        y = self.x.transpose(-1, -2)
        self.assertFalse(y.contiguous)
        z = y.flatten()
        self.assertIsNot(z.storage, self.x.storage)
        self.assertEqual(list(z.values()), [1, 4, 2, 5, 3, 6])
        self.assertTrue(z.contiguous)

    def test_partial_flatten(self):
        y = Tensor(range(24), (2, 2, 3, 2))
        self.assertEqual(y.flatten(1).shape, (2, 12))
        self.assertEqual(y.flatten(1, -2).shape, (2, 6, 2))
        with self.assertRaises(ValueError):
            y.flatten(2, 1)

    def test_all_four_axis_orders(self):
        x = Tensor(range(24), (1, 2, 3, 4))
        for axes in permutations(range(4)):
            y = x.permute(axes)
            self.assertIs(x.storage, y.storage)
            for coord in indices(x.shape):
                self.assertEqual(y[tuple(coord[i] for i in axes)], x[coord])
            self.assertEqual(
                y.permute(tuple(axes.index(i) for i in range(4))).strides, x.strides
            )

    def test_bad_axes(self):
        for order in ((0, 0), (1,), (0, 2), (-3, 1)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                self.x.permute(order)
        with self.assertRaises(ValueError):
            self.x.unsqueeze(3)

    def test_singleton_views(self):
        x = self.x.transpose(0, 1).unsqueeze(0).unsqueeze(-1)
        self.assertEqual(x.shape, (1, 3, 2, 1))
        self.assertEqual(x.squeeze(-1).shape, (1, 3, 2))
        self.assertEqual(x.squeeze(1).shape, x.shape)
        self.assertEqual(x.squeeze().strides, (1, 3))
        self.assertIs(x.storage, self.x.storage)

    def test_singleton_can_remain_contiguous(self):
        self.assertTrue(self.x.unsqueeze(0).transpose(0, 2).transpose(0, 1).contiguous)
        self.assertTrue(tensor([1, 2]).unsqueeze(0).transpose(0, 1).contiguous)


class BroadcastTests(unittest.TestCase):
    def test_read_only_expansion(self):
        a = tensor([[1], [2], [3]])
        x = a.broadcast_to((3, 4))
        self.assertEqual((x.strides, x.size, len(x.storage)), ((1, 0), 12, 3))
        self.assertIs(a.storage, x.storage)
        self.assertEqual([x[1, i] for i in range(4)], [2] * 4)
        with self.assertRaises(TypeError):
            x[0, 0] = 4

    def test_grid(self):
        out = tensor([[1], [2], [3]]) + tensor([[10, 20, 30, 40]])
        self.assertEqual(out.shape, (3, 4))
        for i, j in indices(out.shape):
            self.assertEqual(out[i, j], 1 + i + 10 * (j + 1))

    def test_shapes(self):
        self.assertEqual(broadcast_shape((8, 1, 6, 1), (7, 1, 5)), (8, 7, 6, 5))
        self.assertEqual(broadcast_shape((0,), (1,)), (0,))
        self.assertEqual((tensor(3) + tensor([])).shape, (0,))

    def test_incompatible(self):
        with self.assertRaises(ValueError):
            tensor([1, 2]) + tensor([1, 2, 3])
        with self.assertRaises(ValueError):
            tensor([1, 2]).broadcast_to((1,))
        with self.assertRaises(ValueError):
            tensor([[1]]).broadcast_to((1,))

    def test_channel_width_collision(self):
        x = Tensor(range(1, 19), (1, 3, 2, 3))
        scale = tensor([1, 10, 100])
        a, b = x * scale, x * scale.reshape((1, 3, 1, 1))
        self.assertEqual(a.shape, b.shape)
        self.assertEqual((a[0, 1, 0, 2], b[0, 1, 0, 2]), (900, 90))

    def test_scalar_and_permuted(self):
        x = tensor([[1, 2], [3, 4]]).transpose(0, 1)
        self.assertEqual(list(((x * 2 + 4 - 1) / 2).values()), [2.5, 4.5, 3.5, 5.5])

    def test_reduction_shapes(self):
        x = Tensor(range(24), (2, 3, 4))
        self.assertEqual(x.sum(0).shape, (3, 4))
        self.assertEqual(x.mean((0, -1), True).shape, (1, 3, 1))
        self.assertEqual(x.sum()[()], 276)
        self.assertEqual(list(x.max(-1).values()), [3, 7, 11, 15, 19, 23])
        self.assertEqual(list(x.mean((1, 2)).values()), [5.5, 17.5])

    def test_view_reductions(self):
        x = tensor([[-3], [-6]]).broadcast_to((2, 4)).transpose(0, 1)
        self.assertEqual(list(x.sum(0).values()), [-12, -24])
        self.assertEqual(x.max()[()], -3)
        self.assertTrue(math.isnan(tensor([1, math.nan, 2]).max()[()]))

    def test_no_axes_and_empty(self):
        x = tensor([[], []])
        self.assertEqual(list(x.sum(1).values()), [0, 0])
        self.assertEqual(tensor(4).sum(())[()], 4)
        for op in (x.mean, x.max):
            with self.assertRaises(ValueError):
                op(1)

    def test_bad_reductions(self):
        with self.assertRaises(ValueError):
            tensor([[1]]).sum((1, -1))
        with self.assertRaises(ValueError):
            tensor([2]).sum(-2)

    def test_pairing(self):
        scores, labels = tensor([[0.8], [0.2]]), tensor([1, 0])
        wrong, right = scores - labels, scores.squeeze(1) - labels
        self.assertAlmostEqual((wrong * wrong).mean()[()], 0.34)
        self.assertAlmostEqual((right * right).mean()[()], 0.04)
