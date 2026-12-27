"""Cross-check graph algorithms, feature updates and a public network on CPU."""

from collections import Counter
from itertools import permutations

import networkx as nx
import numpy as np
import torch
from graph import Graph, bfs, components, dfs, dijkstra, pagerank
from main import network, page_graph
from messages import propagate
from spectral import bisect, modes, zero_count


def check(actual, expected) -> float:
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def as_networkx(graph: Graph) -> nx.Graph:
    other = nx.DiGraph() if graph.directed else nx.Graph()
    other.add_nodes_from(graph.nodes)
    for u in graph.nodes:
        for v, w in graph.neighbors(u).items():
            other.add_edge(u, v, weight=w)
    return other


def check_routes(graph: Graph) -> None:
    other = as_networkx(graph)
    for i in graph.nodes:
        hops = bfs(graph, i)
        assert hops.distance == dict(nx.single_source_shortest_path_length(other, i))
        assert dijkstra(graph, i).distance == dict(
            nx.single_source_dijkstra_path_length(other, i)
        )
        assert set(dfs(graph, i)) == set(nx.dfs_preorder_nodes(other, i))


def check_modes(graph: Graph, other: nx.Graph, weight: str | None) -> float:
    matrix = (
        nx.laplacian_matrix(other, nodelist=list(graph.nodes), weight=weight)
        .toarray()
        .astype(float)
    )
    check(graph.laplacian(), matrix)
    spectrum = modes(graph)
    values = np.array([m.value for m in spectrum])
    vectors = np.array([m.vector for m in spectrum]).T
    check(vectors.T @ vectors, np.eye(len(graph.nodes)))
    check(matrix @ vectors, vectors * values)
    assert (
        zero_count(spectrum)
        == len(components(graph))
        == nx.number_connected_components(other)
    )
    return check(values, np.linalg.eigvalsh(matrix))


def random_checks() -> None:
    rng = np.random.default_rng(21)
    rank_gap = mode_gap = 0.0
    for i in range(60):
        graph = Graph(2 + i // 4, directed=bool(i % 2))
        for u in graph.nodes:
            for v in graph.nodes:
                if (u != v if graph.directed else u < v) and rng.random() < 0.22:
                    graph.connect(u, v, int(rng.integers(1, 9)))
        check_routes(graph)
        other = as_networkx(graph)
        if not graph.directed:
            mode_gap = max(mode_gap, check_modes(graph, other, "weight"))
        expected = nx.pagerank(other, alpha=0.85, tol=1e-14, max_iter=500)
        rank_gap = max(
            rank_gap, check(pagerank(graph), [expected[u] for u in graph.nodes])
        )
    check_routes(network(costs=True))
    expected = nx.pagerank(as_networkx(page_graph()), tol=1e-14, max_iter=500)
    check(pagerank(page_graph()), [expected[i] for i in range(4)])
    print(f"NetworkX | 60 random graphs  PageRank gap={rank_gap:.3e}")
    print(f"NumPy | 30 random undirected spectra  eigenvalue gap={mode_gap:.3e}")


def check_layers() -> None:
    rng = np.random.default_rng(22)
    maximum = 0.0
    for count in range(4):
        graph = network(count)
        adjacency = torch.tensor(graph.adjacency(), dtype=torch.float64)
        for self_messages in (False, True):
            a = adjacency + int(self_messages) * torch.eye(6, dtype=torch.float64)
            strength = a.sum(dim=1)
            for symmetric in (False, True):
                if symmetric:
                    scale = torch.diag(strength.rsqrt())
                    mixing = scale @ a @ scale
                else:
                    mixing = a / strength[:, None]
                state = torch.from_numpy(rng.standard_normal((6, 3)))
                local = state.tolist()
                for width in (4, 2):
                    weights = torch.from_numpy(
                        rng.standard_normal((state.shape[1], width))
                    )
                    local = propagate(
                        graph,
                        local,
                        weights.tolist(),
                        include_self=self_messages,
                        symmetric=symmetric,
                    )
                    state = mixing @ state @ weights
                    maximum = max(maximum, check(local, state.numpy()))
    print(f"PyTorch CPU | 32 layer outputs  gap={maximum:.3e}")


def check_relabeling() -> None:
    """Reindex edges, features and output together for every six-node ordering."""
    graph = network()
    data = [[float(i), float(6 - i)] for i in graph.nodes]
    weights = [[1.0], [-0.25]]
    expected = propagate(graph, data, weights, include_self=True)
    checked = 0
    for new_id in permutations(graph.nodes):
        other = Graph(6)
        rows = [[] for _ in graph.nodes]
        for i in graph.nodes:
            rows[new_id[i]] = data[i]
            for j in graph.neighbors(i):
                if i < j:
                    other.connect(new_id[i], new_id[j])
        actual = propagate(other, rows, weights, include_self=True)
        check([actual[j] for j in new_id], expected)
        checked += 1
    print(f"Feature order | {checked} consistent relabelings")


def club() -> None:
    """Read the bundled data in memory. Use group labels only after the split."""
    other = nx.karate_club_graph()
    print(f"Club | nodes={len(other)}  edges={other.number_of_edges()}")
    print("Degree counts", dict(sorted(Counter(dict(other.degree()).values()).items())))
    for weight in (None, "weight"):
        graph = Graph(len(other))
        for u, v, attributes in other.edges(data=True):
            graph.connect(u, v, 1 if weight is None else attributes[weight])
        gap = check_modes(graph, other, weight)
        positive, negative = bisect(graph)
        reference = {
            u for u in graph.nodes if other.nodes[u]["club"] == other.nodes[0]["club"]
        }
        mismatch = len(set(positive) ^ reference)
        matches = max(mismatch, len(other) - mismatch)
        name = "Unit" if weight is None else "Weighted"
        print(
            f"{name} | lambda2={modes(graph)[1].value:.6f}  sizes={sorted([len(positive),len(negative)])}  agreement={matches}/{len(other)}  gap={gap:.3e}"
        )


if __name__ == "__main__":
    random_checks()
    check_layers()
    check_relabeling()
    club()
