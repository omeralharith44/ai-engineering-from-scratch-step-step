"""Which information disappears when two latency readings become one score?"""

import math
from random import Random

from neighborhoods import (
    affinities,
    conditional,
    effective_neighbors,
    fuzzy_union,
    layout_cost,
    membership,
)
from pca import PCA, covariance, mse, rbf_scores

LATENCIES = ((6, 8), (8, 6), (12, 14), (14, 12))


def rings() -> tuple[tuple[float, float], ...]:
    return tuple(
        (radius * math.cos(i * math.pi / 6), radius * math.sin(i * math.pi / 6))
        for radius in (1, 3)
        for i in range(12)
    )


def show_latency() -> None:
    print("Paired service latencies in milliseconds")
    model = PCA.fit(LATENCIES)
    print("Mean:", model.mean)
    for row in covariance(LATENCIES)[1]:
        print("Covariance row:", tuple(round(v, 6) for v in row))
    print("Variances:", tuple(round(v, 6) for v in model.variances))
    print("First axis:", tuple(round(v, 6) for v in model.axes[0]))
    scores = model.transform(LATENCIES, 1)
    restored = model.inverse_transform(scores)
    for row, (score,), estimate in zip(LATENCIES, scores, restored, strict=True):
        print(f"{row} -> {score:+.6f} -> {tuple(round(x,3) for x in estimate)}")
    print(
        f"One axis: {model.explained(1):.2%} variance, MSE = {mse(LATENCIES,restored):.6f}"
    )
    print(f"Components needed for 95%: {model.components_for(0.95)}")
    both = model.inverse_transform(model.transform(LATENCIES, 2))
    print(f"Two axes: MSE = {mse(LATENCIES,both):.6f}")


def show_kernel() -> None:
    rows = rings()
    print("\nRing separation | positive gap means disjoint score ranges")
    for name, scores in [
        ("Linear", PCA.fit(rows).transform(rows, 1)),
        *((f"RBF {g}", rbf_scores(rows, g)) for g in (0.1, 0.5, 1.0, 5.0)),
    ]:
        inner, outer = scores[:12], scores[12:]
        gap = max(min(inner)[0] - max(outer)[0], min(outer)[0] - max(inner)[0])
        print(f"{name:>8}  gap = {gap:+.6f}")


def show_neighbors() -> None:
    print("\nNeighborhoods")
    for sigma in (0.5, 1.0, 2.0):
        weights = conditional((1, 2, 3), sigma)
        print(
            f"sigma={sigma}  probabilities={tuple(round(w,4) for w in weights)}  perplexity={effective_neighbors(weights):.4f}"
        )
    input_rows = ((0, 0, 0), (1, 0, 0), (0, 5, 0), (1, 5, 0))
    p = affinities(input_rows, 1.0)
    y = ((0, 0), (1, 0), (0, 5), (1, 5))
    swapped = (y[0], y[2], y[1], y[3])
    print(
        f"Layout KL: intact={layout_cost(p,y):.6f}, swapped={layout_cost(p,swapped):.6f}"
    )
    a, b = membership(2, 1, 1), membership(2, 1, 2)
    print(f"UMAP edge: forward={a:.6f}, reverse={b:.6f}, union={fuzzy_union(a,b):.6f}")


def show_distances() -> None:
    random = Random(42)
    print("\nIndependent uniform coordinates | 200 distances to the cube center")
    for d in (2, 10, 100, 1000):
        distances = [
            math.sqrt(math.fsum((random.random() - 0.5) ** 2 for _ in range(d)))
            for _ in range(200)
        ]
        print(f"d={d:4d}  farthest/nearest={max(distances)/min(distances):.4f}")


if __name__ == "__main__":
    show_latency()
    show_kernel()
    show_neighbors()
    show_distances()
