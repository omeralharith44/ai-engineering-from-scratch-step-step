import math
import unittest

from dataset import verify
from neighborhoods import (
    affinities,
    conditional,
    effective_neighbors,
    fuzzy_union,
    layout_cost,
    membership,
)


class NeighborhoodTests(unittest.TestCase):
    def test_uniform_neighbors(self):
        self.assertAlmostEqual(effective_neighbors(conditional((3, 3, 3), 1)), 3)

    def test_single_neighbor(self):
        self.assertEqual(effective_neighbors([1, 0, 0]), 1)

    def test_larger_bandwidth(self):
        a, b = (conditional((1, 2, 3), s) for s in (0.5, 2))
        self.assertGreater(a[0], a[1])
        self.assertGreater(a[0], b[0])
        self.assertLess(effective_neighbors(a), effective_neighbors(b))

    def test_distant_points(self):
        self.assertEqual(conditional([1000, 1001], 0.1), (1, 0))

    def test_invalid_bandwidth(self):
        for d, s in (([], 1), ([1], 0), ([-1], 1), ([1], math.nan), ([math.inf], 2)):
            with self.assertRaises(ValueError):
                conditional(d, s)

    def test_invalid_probabilities(self):
        for p in ([], [1, 0.1], [-1, 2], [math.nan]):
            with self.assertRaises(ValueError):
                effective_neighbors(p)

    def test_symmetric_joint(self):
        pairs = affinities([(0, 0), (1, 2), (2, 4)], 1)
        self.assertAlmostEqual(sum(map(sum, pairs)), 1)
        for i in range(3):
            self.assertEqual(pairs[i][i], 0)
            for j in range(3):
                self.assertEqual(pairs[i][j], pairs[j][i])

    def test_perfect_two_point_layout(self):
        self.assertAlmostEqual(layout_cost(((0, 0.5), (0.5, 0)), ((0, 0), (1, 0))), 0)

    def test_scrambling_neighbors(self):
        x = [(0, 0), (1, 0), (0, 5), (1, 5)]
        p = affinities(x, 1)
        self.assertLess(layout_cost(p, x), layout_cost(p, [x[0], x[2], x[1], x[3]]))

    def test_bad_pair_probabilities(self):
        for pairs in (
            [[0, 1], [1, 0]],
            [[0.5, 0], [0, 0.5]],
            [[0, 1.1], [-0.1, 0]],
            [[0, 1]],
        ):
            with self.assertRaises(ValueError):
                layout_cost(pairs, [(0, 0), (1, 0)])

    def test_local_edge(self):
        self.assertEqual(membership(1, 1, 1), 1)
        self.assertEqual(membership(0, 1, 1), 1)
        self.assertAlmostEqual(membership(2, 1, 1), 1 / math.e)

    def test_union_is_symmetric(self):
        self.assertAlmostEqual(fuzzy_union(0.4, 0.5), 0.7)
        self.assertAlmostEqual(fuzzy_union(0.4, 0.5), fuzzy_union(0.5, 0.4))
        self.assertEqual(fuzzy_union(0, 1), 1)

    def test_invalid_edge(self):
        with self.assertRaises(ValueError):
            membership(1, 1, 0)
        with self.assertRaises(ValueError):
            fuzzy_union(1.1, 0.1)

    def test_invalid_archive(self):
        with self.assertRaises(ValueError):
            verify(b"invalid")
