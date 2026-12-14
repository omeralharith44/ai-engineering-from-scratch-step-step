"""Retrieve a service incident by event mix, then inspect its geometry."""

import argparse
from collections.abc import Callable

from geometry import (
    Matrix,
    Vector,
    add,
    angle_degrees,
    cosine,
    dot,
    gram_schmidt,
    independent,
    magnitude,
    matmul,
    matvec,
    project,
    rank,
    scale,
    subtract,
    unit,
)

# Coordinates are always (retries, timeouts). The two counters can overlap.
QUERY = (3.0, 4.0)
INCIDENT_A = (3.0, 4.0)
EXPAND: Matrix = ((1, 0), (0, 1), (1, 1))
WEIGHTS: Matrix = ((0, 0, 1), (1, -1, 0))
FEATURES: Matrix = ((1, 0, 1), (0, 1, 1), (3, 4, 7))
ROTATE: Matrix = ((0, -1), (1, 0))


def scores(
    query: Vector, archive: dict[str, Vector], metric: Callable[[Vector, Vector], float]
) -> dict[str, float]:
    return {key: metric(query, vector) for key, vector in archive.items()}


def display(vector: Vector) -> str:
    return "(" + ", ".join(f"{x:.6g}" for x in vector) + ")"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-retries", type=int, default=10, help="Retry count in B"
    )
    args = parser.parse_args()
    if args.archive_retries <= 0:
        parser.error("B needs a positive retry count for cosine similarity")

    a = QUERY
    b = (float(args.archive_retries), 0.0)
    archive = {"A": INCIDENT_A, "B": b}
    print(f"Query {display(a)} | A {display(INCIDENT_A)} | B {display(b)}")
    for name, metric in (("Dot", dot), ("Cosine", cosine)):
        result = scores(a, archive, metric)
        winner = max(result, key=result.get)
        print(f"{name} | A={result['A']:.4f} B={result['B']:.4f} | first={winner}")

    print(
        f"Length={magnitude(a):g} | unit={display(unit(a))} | angle to B={angle_degrees(a, b):.2f} deg"
    )
    p = project(a, b)
    r = subtract(a, p)
    print(
        f"Projection={display(p)} | residual={display(r)} | residual dot B={dot(r, b):.6f}"
    )
    print(
        f"Rebuilt={display(add(p, r))} | diagonal projection={display(project(a, (1, 1)))}"
    )
    print(f"Double={display(scale(a, 2))} | quarter turn={display(matvec(ROTATE, a))}")

    expanded = matvec(EXPAND, a)
    output = matvec(WEIGHTS, expanded)
    direct = matmul(WEIGHTS, EXPAND)
    print(
        f"Expanded={display(expanded)} | layer={display(output)} | composed={display(matvec(direct, a))}"
    )
    print(f"Feature rank={rank(FEATURES)} | independent rows={independent(FEATURES)}")
    u, v = gram_schmidt((b, a, add(a, b)))
    print(
        f"Basis={display(u)}, {display(v)} | lengths={magnitude(u):g}, {magnitude(v):g} | dot={dot(u, v):g}"
    )


if __name__ == "__main__":
    main()
