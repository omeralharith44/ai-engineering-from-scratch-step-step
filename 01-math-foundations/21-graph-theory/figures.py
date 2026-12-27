"""Draw the same six nodes in every view. Export aggregate numerical results."""

import csv
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from graph import bfs, components, dijkstra
from main import LINKS, network
from messages import propagate
from spectral import modes, zero_count

OUT = Path(__file__).resolve().parent / "outputs"
INK, BLUE, TEAL, ORANGE, GRID = "#172D49", "#235BA5", "#006D62", "#B4461A", "#CBD6E2"
POS = [(0, 1.25), (0, -1.25), (1.9, 0), (4.1, 0), (6, -1.25), (6, 1.25)]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.18, dpi=145)
    plt.close(fig)
    print(name)


def diagram(ax: plt.Axes, path: list[int], color: str) -> None:
    ax.set(aspect="equal", xlim=(-0.7, 6.7), ylim=(-1.85, 1.85))
    ax.axis("off")
    route = {frozenset(pair) for pair in zip(path, path[1:])}
    for u, v, ms in LINKS:
        active = frozenset([u, v]) in route
        x, y = POS[u]
        a, b = POS[v]
        ax.plot(
            [x, a],
            [y, b],
            color=color if active else GRID,
            lw=3.3 if active else 1.6,
            ls="-" if active else "--",
            zorder=1,
        )
        ax.text(
            (x + a) / 2,
            (y + b) / 2,
            str(ms),
            color=color if active else INK,
            weight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none"},
        )
    for i, (x, y) in enumerate(POS):
        ax.scatter([x], [y], s=640, color=color if i in path else "#E7EDF4", zorder=2)
        ax.text(
            x,
            y,
            str(i),
            va="center",
            ha="center",
            color="white" if i in path else INK,
            weight="bold",
            fontsize=12,
        )


def routes() -> None:
    g = network(costs=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), layout="constrained")
    for ax, fn, color, name in zip(
        axes, (bfs, dijkstra), (BLUE, TEAL), ("BFS", "Dijkstra"), strict=True
    ):
        path = fn(g, 0).path_to(5)
        cost = sum(g.neighbors(u)[v] for u, v in zip(path, path[1:]))
        diagram(ax, path, color)
        ax.set_title(
            f"{name}    ·    {len(path)-1} hops    ·    {cost:g} ms", color=color
        )
    fig.suptitle("Route from 0 to 5    /    Link labels show time in ms", weight="bold")
    save(fig, "routes.png")


def matrices() -> None:
    g = network()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
    for ax, label, data in zip(
        axes,
        ("A   ·   Neighbors", "D   ·   Degree", "L   ·   D − A"),
        (g.adjacency(), g.degree_matrix(), g.laplacian()),
        strict=True,
    ):
        ax.imshow(data, cmap="BrBG", vmin=-3, vmax=3)
        for i in g.nodes:
            for j in g.nodes:
                value = data[i][j]
                ax.text(
                    j,
                    i,
                    f"{value:g}",
                    ha="center",
                    va="center",
                    color="white" if value >= 2 else INK,
                    weight="bold" if value else "normal",
                )
        ax.set(xticks=list(g.nodes), yticks=list(g.nodes))
        ax.set_title(label, pad=9)
        ax.add_patch(
            plt.Rectangle((-0.49, 1.51), 5.98, 0.98, fill=False, ec=ORANGE, lw=1.8)
        )
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, "matrices.png")


def partitions() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    spec = modes(network())
    v = spec[1].vector
    left.axhline(0, color=INK, lw=1)
    bars = left.bar(range(6), v, color=[BLUE if x > 0 else TEAL for x in v], width=0.63)
    left.bar_label(bars, fmt="%.3f", padding=3)
    left.set(xticks=range(6), ylim=(-0.62, 0.62), xlabel="Node", ylabel="Coordinate")
    left.set_title("Fiedler vector with one cross link")
    records = []
    for count in range(4):
        g = network(count)
        spectrum = modes(g)
        records.append(
            (
                count,
                len(components(g)),
                zero_count(spectrum),
                round(spectrum[1].value, 9) + 0.0,
            )
        )
    x = [row[0] for row in records]
    y = [row[-1] for row in records]
    right.plot(x, y, "o-", color=ORANGE, lw=2.3, ms=8)
    for k, value in zip(x, y, strict=True):
        right.annotate(
            f"{value:.3f}",
            (k, value),
            xytext=(-10 if k in (1, 2) else 0, 12),
            textcoords="offset points",
            ha="center",
            color=ORANGE,
            weight="bold",
        )
    right.set(
        xlim=(-0.3, 3.3),
        ylim=(-0.15, 2.38),
        xticks=x,
        xlabel="Links between triangles",
        ylabel="Second eigenvalue",
    )
    right.set_title("Stronger connections raise the gap")
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, alpha=0.65)
        ax.spines[["right", "top"]].set_visible(False)
    save(fig, "connectivity.png")
    with (OUT / "connectivity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["cross_links", "components", "zero_modes", "lambda2"])
        writer.writerows(records)


def spread() -> None:
    g = network()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    for ax in axes:
        ax.set(xticks=list(g.nodes), ylim=(0, 6.9), xlabel="Node")
        ax.grid(axis="y", color=GRID, alpha=0.55)
        ax.spines[["right", "top"]].set_visible(False)
    state = [[6.0]] + [[0.0] for _ in range(5)]
    for step, ax in enumerate(axes):
        values = [r[0] for r in state]
        bars = ax.bar(
            g.nodes,
            values,
            color=[BLUE if i < 3 else TEAL for i in g.nodes],
            width=0.68,
        )
        ax.bar_label(bars, labels=[f"{x:.3g}" if x else "" for x in values], padding=3)
        ax.set_title(f"Round {step}")
        state = propagate(g, state, [[1]])
    axes[0].set_ylabel("Feature value")
    save(fig, "messages.png")


def degrees() -> None:
    graph = nx.karate_club_graph()
    counts = np.bincount([d for _, d in graph.degree()])
    fig, ax = plt.subplots(figsize=(8.6, 3.2), layout="constrained")
    bars = ax.bar(range(1, len(counts)), counts[1:], color=BLUE)
    ax.bar_label(bars, labels=[str(v) if v else "" for v in counts[1:]], padding=3)
    ax.set(
        xticks=range(1, len(counts)),
        xlabel="Number of neighbors",
        ylabel="Nodes",
        ylim=(0, 13),
    )
    ax.set_title("Club network    ·    34 nodes and 78 links", loc="left")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color=GRID, alpha=0.55)
    save(fig, "degrees.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.edgecolor": GRID,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
        }
    )
    routes()
    matrices()
    partitions()
    spread()
    degrees()
