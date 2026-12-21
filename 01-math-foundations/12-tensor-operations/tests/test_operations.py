"""Independent values for contractions, pooling and the shape trace."""

import math
import unittest

from operations import attention_shapes, attention_trace, einsum, masked_mean, pairwise
from tensor import Tensor, tensor


class ContractionTests(unittest.TestCase):
    def test_dot(self):
        x = einsum("i, i -> ", tensor([1, 2, 3]), tensor([4, 5, 6]))
        self.assertEqual((x.shape, x[()]), ((), 32))

    def test_outer(self):
        y = einsum("i,j->ij", tensor([1, 2, 3]), tensor([10, 20]))
        self.assertEqual(y.shape, (3, 2))
        self.assertEqual(list(y.values()), [10, 20, 20, 40, 30, 60])

    def test_product(self):
        a = Tensor(range(1, 7), (2, 3))
        b = Tensor(range(1, 7), (3, 2))
        self.assertEqual(list(einsum("ik,kj->ij", a, b).values()), [22, 28, 49, 64])

    def test_diagonal_trace(self):
        a = tensor([[1, 2], [3, 4]])
        self.assertEqual(list(einsum("ii->i", a).values()), [1, 4])
        self.assertEqual(einsum("ii->", a)[()], 5)

    def test_transpose_and_sum(self):
        a = Tensor(range(6), (2, 3))
        self.assertEqual(list(einsum("ij->ji", a).values()), [0, 3, 1, 4, 2, 5])
        self.assertEqual(list(einsum("ij->j", a).values()), [3, 5, 7])

    def test_batch_isolation(self):
        a = tensor([[[2, 3]], [[4, 5]]])
        b = tensor([[[1], [0]], [[0], [10]]])
        out = einsum("bij,bjk->bik", a, b)
        self.assertEqual(out.shape, (2, 1, 1))
        self.assertEqual(list(out.values()), [2, 50])

    def test_three_inputs(self):
        x = tensor([1, 2, 3])
        a = tensor([[1, 0, 0], [0, 2, 0], [0, 0, 3]])
        self.assertEqual(einsum("i,ij,j->", x, a, tensor([1, 1, 1]))[()], 14)

    def test_views_and_scalar(self):
        x = tensor([2, 3]).broadcast_to((3, 2))
        self.assertEqual(list(einsum("ij,->j", x, tensor(2)).values()), [12, 18])

    def test_empty_contraction(self):
        x = einsum("ij,jk->ik", Tensor([], (2, 0)), Tensor([], (0, 3)))
        self.assertEqual(list(x.values()), [0] * 6)

    def test_bad_labels(self):
        for text in (
            "ij",
            "ij->->ji",
            "ij->k",
            "ij->ii",
            "i->i",
            "i1->i",
            "ii->",
            "ij,ij->ij",
            "...->",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                einsum(text, Tensor(range(6), (2, 3)))

    def test_bad_dimensions(self):
        with self.assertRaises(ValueError):
            einsum("i,i->", tensor([1]), tensor([2, 3]))


class ApplicationTests(unittest.TestCase):
    def test_distances(self):
        out = pairwise(tensor([[0, 0], [3, 4]]), tensor([[3, 4], [0, 0], [3, 0]]))
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(list(out.values()), [5, 0, 3, 0, 5, 4])

    def test_bad_point_sets(self):
        with self.assertRaises(ValueError):
            pairwise(tensor([[1, 2]]), tensor([[3]]))

    def test_ignore_padding(self):
        x = tensor([[[1, 2], [5, 6], [999, 999]], [[0, 0], [20, 10], [0, 0]]])
        y = masked_mean(x, tensor([[1, 1, 0], [0, 1, 0]]))
        self.assertEqual((y.shape, list(y.values())), ((2, 2), [3, 4, 20, 10]))

    def test_mask_rejection(self):
        x = Tensor(range(4), (1, 2, 2))
        for mask in ([[0, 0]], [[1, 2]], [1, 0], [[1], [0]]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                masked_mean(x, tensor(mask))

    def test_reference_sizes(self):
        self.assertEqual(
            list(attention_shapes(2, 8, 64, 4).values()),
            [
                (2, 8, 64),
                (2, 8, 64),
                (2, 8, 4, 16),
                (2, 4, 8, 16),
                (2, 4, 8, 8),
                (2, 4, 8, 8),
                (2, 4, 8, 16),
                (2, 8, 4, 16),
                (2, 8, 64),
                (2, 8, 64),
            ],
        )

    def test_invalid_sizes(self):
        for args in ((2, 8, 63, 4), (1, 0, 4, 1), (1, 2, 4, 0), (True, 3, 4, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                attention_shapes(*args)

    def test_malformed_trace(self):
        with self.assertRaises(ValueError):
            attention_trace(tensor([[[1, 2]]]), (tensor([[1]]),) * 4, 1)
        with self.assertRaises(ValueError):
            attention_trace(tensor([[1, 2]]), (), 1)

    def test_uniform_average(self):
        x = tensor([[[2, 4], [6, 8], [10, 12]]])
        zero = tensor([[0, 0], [0, 0]])
        eye = tensor([[1, 0], [0, 1]])
        trace = attention_trace(x, (zero, zero, eye, eye), 2)
        self.assertEqual(trace["heads"].shape, (1, 2, 3, 1))
        for value in trace["weights"].values():
            self.assertAlmostEqual(value, 1 / 3)
        for val, expected in zip(trace["output"].values(), [6, 8] * 3, strict=True):
            self.assertAlmostEqual(val, expected)

    def test_identity_single_position(self):
        x = tensor([[[1, 2, 3, 4]], [[7, 8, 9, 10]]])
        eye = Tensor((int(i == j) for i in range(4) for j in range(4)), (4, 4))
        trace = attention_trace(x, (eye,) * 4, 2)
        self.assertEqual(list(trace["output"].values()), list(x.values()))

    def test_positions_and_heads_are_distinct(self):
        x = tensor([[[1, 10], [2, 20]]])
        eye = tensor([[1, 0], [0, 1]])
        trace = attention_trace(x, (eye,) * 4, 2)
        self.assertEqual(list(trace["heads"].values()), [1, 2, 10, 20])
        self.assertAlmostEqual(trace["weights"][0, 0, 0, 0], 1 / (1 + math.e))
        self.assertEqual(trace["scores"][0, 1, 0, 1], 200)
        for total in trace["weights"].sum(-1).values():
            self.assertAlmostEqual(total, 1)
