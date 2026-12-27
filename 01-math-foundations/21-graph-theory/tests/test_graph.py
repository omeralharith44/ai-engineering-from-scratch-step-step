import math
import unittest

from graph import Graph, bfs, components, dfs, dijkstra, pagerank
from main import network, page_graph


class StructureTests(unittest.TestCase):
    def test_node_count(self):
        for n in (0, -2, True, 2.5):
            with self.assertRaises(ValueError):
                Graph(n)

    def test_endpoints(self):
        g = Graph(3)
        for u, v in ((-1, 2), (0, 3), (0, 1.5), (True, 2)):
            with self.assertRaises(ValueError):
                g.connect(u, v)
        self.assertEqual(g.degree(0), 0)

    def test_invalid_weight(self):
        for weight in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                Graph(2).connect(0, 1, weight)

    def test_loop(self):
        with self.assertRaises(ValueError):
            Graph(2).connect(1, 1)

    def test_read_only_view(self):
        g = network()
        with self.assertRaises(TypeError):
            g.neighbors(1)[2] = 9

    def test_update(self):
        g = Graph(2)
        g.connect(0, 1, 3)
        g.connect(1, 0, 5)
        self.assertEqual(g.adjacency(), [[0, 5], [5, 0]])
        self.assertEqual(g.degree(0), 1)

    def test_direction(self):
        g = Graph(2, directed=True)
        g.connect(0, 1, 4)
        self.assertEqual(g.adjacency(), [[0, 4], [0, 0]])
        self.assertEqual(g.strength(1), 0)

    def test_degrees(self):
        g = network(costs=True)
        self.assertEqual(g.degree(2), 3)
        self.assertEqual(g.strength(2), 12)
        self.assertEqual(g.degree_matrix()[2], [0, 0, 12, 0, 0, 0])

    def test_matrix_copy(self):
        g = network()
        a = g.adjacency()
        a[0][1] = 7
        self.assertEqual(g.neighbors(0)[1], 1)
        self.assertEqual(a[1][0], 1)

    def test_edge_count(self):
        for count in range(4):
            g = network(count)
            self.assertEqual(sum(g.degree(i) for i in g.nodes), 2 * (6 + count))

    def test_invalid_crossings(self):
        for n in (-1, 4, True):
            with self.assertRaises(ValueError):
                network(n)


class TraversalTests(unittest.TestCase):
    def test_breadth(self):
        search = bfs(network(), 0)
        self.assertEqual(search.order, [0, 2, 1, 3, 5, 4])
        self.assertEqual(search.distance, {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 3})

    def test_depth(self):
        self.assertEqual(dfs(network(), 0), [0, 2, 3, 5, 4, 1])

    def test_first_discovery(self):
        search = bfs(network(2), 0)
        self.assertEqual(search.path_to(5), [0, 5])
        self.assertEqual(len(search.order), 6)

    def test_weighted_route(self):
        g = network(costs=True)
        self.assertEqual(bfs(g, 0).path_to(5), [0, 2, 3, 5])
        search = dijkstra(g, 0)
        self.assertEqual(search.path_to(5), [0, 1, 2, 3, 4, 5])
        self.assertEqual(search.distance[5], 7)

    def test_stale_queue_entries(self):
        search = dijkstra(network(costs=True), 0)
        self.assertEqual(search.order, [0, 1, 2, 3, 4, 5])

    def test_unit_weights(self):
        for n in range(4):
            g = network(n)
            for i in g.nodes:
                self.assertEqual(bfs(g, i).distance, dijkstra(g, i).distance)

    def test_isolated_source(self):
        for method in (bfs, dijkstra):
            search = method(Graph(3), 1)
            self.assertEqual(search.path_to(1), [1])
            self.assertEqual(search.path_to(2), [])
            self.assertNotIn(2, search.distance)

    def test_one_way(self):
        g = page_graph()
        self.assertEqual(dfs(g, 3), [3])
        self.assertEqual(bfs(g, 3).path_to(2), [])
        self.assertEqual(dijkstra(g, 2).path_to(3), [2, 3])

    def test_invalid_source(self):
        for method in (bfs, dfs, dijkstra):
            with self.assertRaises(ValueError):
                method(network(), -1)

    def test_long_chain(self):
        g = Graph(1500)
        for node in range(1499):
            g.connect(node, node + 1)
        self.assertEqual(dfs(g, 0), list(g.nodes))

    def test_components(self):
        self.assertEqual(components(Graph(3)), [[0], [1], [2]])
        self.assertEqual(
            list(map(sorted, components(network(0)))), [[0, 1, 2], [3, 4, 5]]
        )
        self.assertEqual(len(components(network())), 1)

    def test_directed_components(self):
        with self.assertRaises(ValueError):
            components(page_graph())


class RankTests(unittest.TestCase):
    def test_directed_degrees(self):
        g = page_graph()
        self.assertEqual([g.in_degree(i) for i in g.nodes], [1, 1, 2, 1])
        self.assertEqual([g.degree(i) for i in g.nodes], [2, 1, 2, 0])

    def test_full_mass(self):
        ranks = pagerank(page_graph())
        self.assertAlmostEqual(sum(ranks), 1, places=12)
        self.assertEqual(ranks.index(max(ranks)), 2)

    def test_all_dangling(self):
        self.assertEqual(pagerank(Graph(4, directed=True)), [0.25] * 4)

    def test_uniform_restart(self):
        self.assertEqual(pagerank(page_graph(), 0), [0.25] * 4)

    def test_weighted_links(self):
        g = Graph(3, directed=True)
        g.connect(0, 1, 1)
        g.connect(0, 2, 3)
        scores = pagerank(g)
        self.assertAlmostEqual(scores[2] - scores[0], 3 * (scores[1] - scores[0]))

    def test_single_edge_with_sink(self):
        g = Graph(2, directed=True)
        g.connect(0, 1)
        self.assertAlmostEqual(pagerank(g, 0.5)[0], 0.4)

    def test_iteration_limit(self):
        with self.assertRaises(ArithmeticError):
            pagerank(page_graph(), limit=1)

    def test_invalid_settings(self):
        for args in (
            {"damping": 1},
            {"damping": -1},
            {"tolerance": math.nan},
            {"tolerance": 0},
            {"limit": 0},
        ):
            with self.assertRaises(ValueError):
                pagerank(page_graph(), **args)
