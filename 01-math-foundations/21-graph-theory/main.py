"""Explore a synthetic relay network, then rank a separate set of linked pages."""

from graph import Graph, bfs, components, dfs, dijkstra, pagerank
from messages import propagate
from spectral import bisect, modes, zero_count

# Endpoints and synthetic transit time in milliseconds, in insertion order.
LINKS = ((0, 2, 9), (0, 1, 1), (2, 3, 1), (1, 2, 2), (3, 5, 8), (3, 4, 2), (4, 5, 1))
CROSSINGS = ((2, 3), (0, 5), (1, 4))


def network(crossings: int = 1, *, costs: bool = False) -> Graph:
    """Use unit affinities for structure or positive time costs for routing."""
    if type(crossings) is not int or crossings not in range(4):
        raise ValueError("Choose zero to three links between the triangles.")
    g = Graph(6)
    for u, v, ms in LINKS:
        if (u, v) == CROSSINGS[0] and not crossings:
            continue
        g.connect(u, v, ms if costs else 1)
    for u, v in CROSSINGS[1:crossings]:
        g.connect(u, v, 10 if costs else 1)
    return g


def routes() -> None:
    g = network(costs=True)
    hops = bfs(g, 0)
    best = dijkstra(g, 0)
    print("BFS order", hops.order)
    print("DFS order", dfs(g, 0))
    print("Hop counts by node", [hops.distance[i] for i in g.nodes])
    for name, search in (("BFS", hops), ("Dijkstra", best)):
        path = search.path_to(5)
        cost = sum(g.neighbors(u)[v] for u, v in zip(path, path[1:]))
        print(f"{name} | {path}  hops={len(path)-1}  cost={cost:g} ms")


def structure() -> None:
    g = network()
    print("Degrees", [g.degree(i) for i in g.nodes])
    for count in range(4):
        variant = network(count)
        spectrum = modes(variant)
        print(
            f"Cross links={count}  components={len(components(variant))}  zero modes={zero_count(spectrum)}  lambda2={spectrum[1].value:z.6f}"
        )
    spectrum = modes(g)
    print(
        "Eigenvalues",
        [round(m.value, 6) if abs(m.value) > 1e-10 else 0.0 for m in spectrum],
    )
    print("Fiedler vector", [round(v, 6) for v in spectrum[1].vector])
    print("Sign cut", bisect(g))


def messages() -> None:
    g = network()
    initial = [[6.0]] + [[0.0] for _ in range(5)]
    first = propagate(g, initial, [[1.0]])
    second = propagate(g, first, [[1.0]])
    for step, state in enumerate((initial, first, second)):
        print(f"Round {step}", [round(row[0], 6) for row in state])
    hidden = propagate(g, initial, [[1.0, 2.0]])
    projected = propagate(g, hidden, [[1.0], [0.5]])
    print(f"Two linear maps | node 3={projected[3][0]:.6f}")
    with_self = propagate(g, initial, [[1.0]], include_self=True, symmetric=True)
    print("Symmetric with self", [round(row[0], 6) for row in with_self])


def page_graph() -> Graph:
    pages = Graph(4, directed=True)
    for u, v in ((0, 1), (0, 2), (1, 2), (2, 0), (2, 3)):
        pages.connect(u, v)
    return pages


if __name__ == "__main__":
    routes()
    structure()
    messages()
    ranks = pagerank(page_graph())
    print("PageRank", [round(p, 6) for p in ranks])
    print(f"Total score={sum(ranks):.6f}")
