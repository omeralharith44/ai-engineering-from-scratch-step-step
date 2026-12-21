"""How six ways of comparing the same incident change its nearest match."""

import math

from comparisons import edit_distance, jaccard, kl, wasserstein
from distances import (
    Mahalanobis,
    Score,
    Vector,
    cosine,
    cosine_distance,
    covariance,
    distance,
    dot,
    top_k,
    unit,
    vector,
)

# Fixed-length monitoring windows. Coordinates are (retries, timeouts).
QUERY = (30.0, 40.0)
ARCHIVE = {
    "A": (40.0, 40.0),
    "B": (38.0, 43.0),
    "C": (60.0, 80.0),
    "D": (38.0, 48.0),
    "E": (37.0, 33.0),
    "F": (80.0, 70.0),
}
# Separate calibration windows, centered as in the earlier PCA lab.
BASELINE = ((26.0, 38.0), (28.0, 36.0), (32.0, 44.0), (34.0, 42.0))


def measures() -> dict[str, tuple[Score, bool]]:
    return {
        "L1": (lambda a, b: distance(a, b, 1), False),
        "L2": (distance, False),
        "Linf": (lambda a, b: distance(a, b, math.inf), False),
        "Cosine": (cosine_distance, False),
        "Mahalanobis": (Mahalanobis(covariance(BASELINE)), False),
        "Dot": (dot, True),
    }


def penalties(z: Vector, strength: float) -> tuple[Vector, Vector]:
    """Minimize half squared error to z with L1 or half squared L2 penalties."""
    z = vector(z)
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Use a finite nonnegative penalty.")
    sparse = tuple(
        math.copysign(abs(x) - strength, x) if abs(x) > strength else 0.0 for x in z
    )
    smooth = tuple(x / (1 + strength) for x in z)
    return sparse, smooth


def incident_search() -> None:
    metrics = measures()
    print("Incident search | (retries, timeouts) | query", QUERY)
    print("ID       L1       L2     Linf   1-cosine   Mahalanobis     dot")
    for key, row in ARCHIVE.items():
        a, b, c, d, e, f = (op(QUERY, row) for op, _ in metrics.values())
        print(f"{key}   {a:7.2f}  {b:7.3f}  {c:7.2f}   {d:8.6f}    {e:9.4f}  {f:6.0f}")
    for name, (op, maximize) in metrics.items():
        neighbors = top_k(QUERY, ARCHIVE, op, 3, maximize=maximize)
        print(f"{name:12} top 3: {' '.join(key for key,_ in neighbors)}")
    scaled = {key: unit(row) for key, row in ARCHIVE.items()}
    rankings = []
    for op, maximize in ((cosine_distance, False), (distance, False), (dot, True)):
        result = top_k(unit(QUERY), scaled, op, len(scaled), maximize=maximize)
        rankings.append([key for key, _ in result])
    if not rankings[0] == rankings[1] == rankings[2]:
        raise AssertionError("Unit-vector rankings disagree.")
    print("Unit vectors | cosine, L2 and dot:", " ".join(rankings[0]))


def examples() -> None:
    a, b = (1.0, 2.0, 3.0), (4.0, 0.0, 6.0)
    print(
        "Reference pair | L1, L2, L3, Linf:",
        tuple(round(distance(a, b, p), 6) for p in (1, 2, 3, math.inf)),
    )
    for x, y in (((3.0, 4.0), (12.0, 16.0)), ((0.1, 0.0), (0.0, 0.1))):
        print(f"{x} vs {y}: cosine={cosine(x,y):.6f}  L2={distance(x,y):.6f}")
    left = {"cache", "retry", "timeout"}
    right = {"retry", "timeout", "queue", "worker"}
    print(f"Tags | Jaccard={jaccard(left,right):.3f}")
    print("Edits | cache -> caches:", edit_distance("cache", "caches"))
    p, q = (0.9, 0.1), (0.5, 0.5)
    print(f"KL | forward={kl(p,q):.6f}  reverse={kl(q,p):.6f} nats")
    early, late, flat = (0.5, 0.5, 0.0, 0.0), (0.0, 0.0, 0.5, 0.5), (0.25,) * 4
    print(f"Disjoint | KL={kl(early,late)}  W1={wasserstein(early,late):g} bins")
    print(f"Uniform to late | W1={wasserstein(flat,late):g} bin")
    print(f"Disjoint | W1={wasserstein(early,late,(0.,10.,20.,30.)):g} ms")
    errors = (1.0, -1.0, 4.0)
    print(
        f"Errors {errors} | MAE={distance(errors,(0.,)*3,1)/3:.2f}  MSE={dot(errors,errors)/3:.2f}"
    )
    sparse, smooth = penalties((3.0, 0.5), 1.0)
    print(f"Penalty demo | L1={sparse}  squared L2={smooth}")


if __name__ == "__main__":
    incident_search()
    examples()
