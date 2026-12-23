"""Trace a quarter turn, two periodic components and a relative position."""

import math
import random

from plane import Pair, matrix_turn, roots, unit
from rotations import encoding, rates, samples, score, transform


def coords(p: Pair) -> str:
    a, b = (round(value, 6) + 0.0 for value in (p.real, p.imag))
    return f"({a:g}, {b:g})"


def orbit() -> tuple[Pair, ...]:
    p = Pair(1)
    points = [p]
    step = unit(math.pi / 6)
    for _ in range(12):
        p = p * step
        points.append(p)
    return tuple(points)


def matrix_check() -> float:
    rng = random.Random(19)
    points = [Pair(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(10)]
    angles = [rng.uniform(-math.pi, math.pi) for _ in range(10)]
    return max(abs(p * unit(t) - matrix_turn(p, t)) for p in points for t in angles)


def arithmetic() -> None:
    z = Pair(3, 4)
    i = Pair(0, 1)
    print(
        f"Point {coords(z)} | magnitude={abs(z):g}  phase={math.degrees(z.phase()):.4f} deg"
    )
    print("Quarter turns | " + " -> ".join(coords(z * i**k) for k in range(5)))
    print(
        f"Product={coords(Pair(2,3)*Pair(4,-1))}  quotient={coords(Pair(5,2)/Pair(1,-3))}"
    )
    print(f"Euler identity | absolute error={abs(unit(math.pi)+1):.3e}")
    print(f"12 turns of 30 deg | closing error={abs(orbit()[-1]-1):.3e}")
    r = roots(8)
    step_error = max(abs(z * r[1] - r[(k + 1) % 8]) for k, z in enumerate(r))
    print(f"8 roots | sum magnitude={abs(sum(r)):.3e}  max step error={step_error:.3e}")
    print(
        f"Rotation matrix | 10 points x 10 angles  largest distance={matrix_check():.3e}"
    )


def signals() -> None:
    quartet = transform([1, 0, -1, 0])
    print("Four samples | " + " ".join(coords(z) for z in quartet))
    data = samples()
    bins = transform(data)
    restored = transform(bins, inverse=True)
    print("32 samples | nonzero bins above 1e-10")
    for k, z in enumerate(bins):
        if abs(z) > 1e-10:
            print(
                f"k={k:2d}  value={coords(z)}  magnitude={abs(z):g}  angle={math.degrees(z.phase()):.1f} deg"
            )
    print(
        f"Full complex reconstruction | max error={max(abs(z-v) for z,v in zip(restored,data,strict=True)):.3e}"
    )
    delay = data[-1:] + data[:-1]
    shifted = transform(delay)
    gap = max(abs(abs(a) - abs(b)) for a, b in zip(bins, shifted, strict=True))
    print(
        f"One-sample circular delay | magnitude gap={gap:.3e}  phase change at k=3 is {math.degrees((shifted[3]/bins[3]).phase()):.2f} deg"
    )


def positions() -> None:
    print(f"Rates | {rates(8)}")
    print(f"Position 1 | {tuple(round(x,5) for x in encoding(1,8))}")
    q, k = Pair(2, 1), Pair(1, 2)
    for m, n in ((0, 0), (1, 3), (6, 8), (3, 1)):
        print(
            f"Query={m}  key={n}  offset={n-m:2d}  dot={score(q,k,m,n,math.pi/4):.6g}"
        )


if __name__ == "__main__":
    arithmetic()
    signals()
    positions()
