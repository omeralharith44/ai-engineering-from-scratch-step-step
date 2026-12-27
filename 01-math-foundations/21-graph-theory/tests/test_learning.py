import math
import unittest

from graph import Graph, bfs, components
from main import network, page_graph
from messages import propagate
from spectral import bisect, modes, zero_count


class SpectralTests(unittest.TestCase):
    def test_laplacian(self):
        self.assertEqual(network().laplacian()[2], [-1, -1, 3, -1, 0, 0])

    def test_symmetric_zero_sums(self):
        matrix = network(costs=True).laplacian()
        self.assertTrue(all(sum(row) == 0 for row in matrix))
        self.assertEqual(matrix, [list(row) for row in zip(*matrix)])

    def test_edge_energy(self):
        g = network()
        x = [1, 1, 1, -1, -1, -1]
        energy = sum(
            x[i] * w * x[j]
            for i, row in enumerate(g.laplacian())
            for j, w in enumerate(row)
        )
        self.assertEqual(energy, 4)

    def test_eigen_equation(self):
        for g in (network(), network(2, costs=True), network(0)):
            a = g.laplacian()
            for mode in modes(g):
                self.assertGreaterEqual(mode.value, -1e-11)
                self.assertAlmostEqual(math.hypot(*mode.vector), 1)
                for i, row in enumerate(a):
                    value = sum(w * x for w, x in zip(row, mode.vector, strict=True))
                    self.assertAlmostEqual(
                        value, mode.value * mode.vector[i], places=10
                    )

    def test_orthogonality(self):
        spectrum = modes(network())
        for i, mode in enumerate(spectrum):
            for other in spectrum[:i]:
                self.assertAlmostEqual(
                    sum(x * y for x, y in zip(mode.vector, other.vector, strict=True)),
                    0,
                )

    def test_algebraic_connectivity(self):
        values = [modes(network(n))[1].value for n in range(4)]
        for actual, expected in zip(
            values, [0, (5 - math.sqrt(17)) / 2, 1, 2], strict=True
        ):
            self.assertAlmostEqual(actual, expected)

    def test_component_match(self):
        for g in (Graph(1), Graph(3), network(0), network(), network(3)):
            self.assertEqual(zero_count(modes(g)), len(components(g)))

    def test_two_groups(self):
        for g in (network(0), network(1)):
            self.assertEqual(
                {frozenset(x) for x in bisect(g)},
                {frozenset([0, 1, 2]), frozenset([3, 4, 5])},
            )

    def test_many_components(self):
        for size in (1, 3):
            with self.assertRaises(ValueError):
                bisect(Graph(size))

    def test_symmetric_requirement(self):
        for fn in (modes, bisect):
            with self.assertRaises(ValueError):
                fn(page_graph())

    def test_tiny_uniform_scale(self):
        g = Graph(2)
        g.connect(0, 1, 1e-20)
        self.assertEqual(zero_count(modes(g)), 1)
        self.assertAlmostEqual(modes(g)[1].value / 1e-20, 2)

    def test_weak_link(self):
        g = network()
        g.connect(2, 3, 1e-13)
        self.assertEqual(len(components(g)), 1)
        with self.assertRaises(ArithmeticError):
            bisect(g)

    def test_no_convergence(self):
        with self.assertRaises(ArithmeticError):
            modes(network(), max_sweeps=1)


class MessageTests(unittest.TestCase):
    def test_one_round(self):
        data = [[6], [0], [0], [0], [0], [0]]
        self.assertEqual(
            propagate(network(), data, [[1]]), [[0], [3], [2], [0], [0], [0]]
        )
        self.assertEqual(data, [[6], [0], [0], [0], [0], [0]])

    def test_two_rounds(self):
        g = network()
        hidden = propagate(g, [[6], [0], [0], [0], [0], [0]], [[1, 2]])
        self.assertEqual(hidden[2], [2, 4])
        output = propagate(g, hidden, [[1], [0.5]])
        self.assertAlmostEqual(output[3][0], 4 / 3)
        self.assertEqual(output[4], [0])

    def test_weighted_mean(self):
        g = Graph(3)
        g.connect(0, 1)
        g.connect(0, 2, 3)
        self.assertEqual(propagate(g, [[0], [2], [6]], [[1]])[0], [5])

    def test_constant_features(self):
        self.assertEqual(propagate(network(), [[3]] * 6, [[2]]), [[6]] * 6)

    def test_self_message(self):
        data = [[6], [0], [0], [0], [0], [0]]
        state = propagate(network(), data, [[1]], include_self=True, symmetric=True)
        self.assertAlmostEqual(state[0][0], 2)
        self.assertAlmostEqual(state[2][0], math.sqrt(3))

    def test_isolated(self):
        for symmetric in (False, True):
            self.assertEqual(
                propagate(Graph(1), [[5]], [[2]], symmetric=symmetric), [[0]]
            )
            self.assertEqual(
                propagate(
                    Graph(1), [[5]], [[2]], include_self=True, symmetric=symmetric
                ),
                [[10]],
            )

    def test_exact_walk_vs_hop_radius(self):
        g = Graph(3)
        g.connect(0, 1)
        g.connect(1, 2)
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for loops in (False, True):
            first = propagate(g, identity, identity, include_self=loops)
            second = propagate(g, first, identity, include_self=loops)
            sources = {j for j, value in enumerate(second[0]) if value}
            self.assertEqual(sources, set(bfs(g, 0).distance) if loops else {0, 2})

    def test_bad_shapes(self):
        g = Graph(2)
        for x, w in (
            ([], [[1]]),
            ([[2], [3, 2]], [[1]]),
            ([[1], [3]], []),
            ([[1], [2]], [[]]),
            ([[math.nan], [4]], [[1]]),
        ):
            with self.assertRaises(ValueError):
                propagate(g, x, w)

    def test_directed_requires_policy(self):
        with self.assertRaises(ValueError):
            propagate(page_graph(), [[1]] * 4, [[1]])
