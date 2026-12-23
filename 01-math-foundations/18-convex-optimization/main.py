"""Run the timing fit, chord checks, solver comparisons and constraints."""

import math

from constraints import Allocation, projected_fit
from curvature import (
    TIMING,
    VALLEY,
    WELLS,
    Point,
    Surface,
    bowl,
    chord_gap,
    probe,
    spectrum,
)
from solvers import minimize

GALLERY = {
    "quartic": lambda v: v[0] ** 4,
    "sine": lambda v: math.sin(v[0]),
    "squares": lambda v: v[0] ** 2 + v[1] ** 2,
    "product": lambda v: v[0] * v[1],
    "ReLU": lambda v: max(0.0, v[0]),
}
SCALES = (1, 10, 50, 100, 500)
START = (10.0, 10.0)
GOAL = 1e-10

EXPONENTIAL = Surface(
    lambda p: math.expm1(p[0]) - p[0] + p[1] ** 2,
    lambda p: (math.expm1(p[0]), 2 * p[1]),
    lambda p: (math.exp(p[0]), 0.0, 2.0),
)


def spike(p: Point) -> float:
    return max(0.0, 1 - 1e6 * abs(p[0]))


def fmt(p: Point) -> str:
    return f"({p[0]:.6g}, {p[1]:.6g})"


def geometry() -> None:
    run = minimize(TIMING, (0.0, 0.0))
    print(
        f"Batch | Newton steps={run.steps}  costs={fmt(run.points[-1])}  SSE={run.losses[-1]:.3f}  eigenvalues={fmt(spectrum(TIMING.hessian((0,0))))}"
    )
    for name, f in GALLERY.items():
        trial = probe(f)
        print(f"Chord search | {name:8s}  violations={trial.violations}/2000")
    gap = chord_gap(spike, (-1.0, 0.0), (1.0, 0.0), 0.5)
    print(
        f"Narrow peak | violations={probe(spike).violations}/2000  midpoint gap={gap:g}"
    )
    for p in ((1.0, 1.0), (-1.0, 1.0), (0.0, 1.0)):
        print(
            f"Rosenbrock | p={fmt(p)}  gradient={fmt(VALLEY.gradient(p))}  eigenvalues={fmt(spectrum(VALLEY.hessian(p)))}"
        )


def race(scale: float):
    objective = bowl(scale)
    gd = minimize(objective, START, rate=1 / (2 * scale), target=GOAL, budget=20000)
    newton = minimize(objective, START, target=GOAL, budget=20)
    if gd.reason != "target" or newton.reason != "target":
        raise ArithmeticError("An optimizer missed the common loss threshold.")
    return gd, newton


def methods() -> None:
    print("Loss below 1e-10 | start=(10, 10)  GD rate=1/(2c)")
    for c in SCALES:
        gd, newton = race(c)
        print(
            f"c={c:3d}  GD={gd.steps:5d}  Newton={newton.steps}  GD loss={gd.losses[-1]:.3e}"
        )
    local = minimize(EXPONENTIAL, (0.1, 0.0), budget=3)
    print("Newton errors | " + " -> ".join(f"{abs(p[0]):.4g}" for p in local.points))
    nonquadratic = minimize(VALLEY, (-1.2, 1.0), target=1e-12)
    print(
        f"Damped Newton | steps={nonquadratic.steps}  halvings={nonquadratic.halvings}  stop={nonquadratic.reason}  loss={nonquadratic.losses[-1]:.3e}"
    )
    for x in (-2.0, 2.0):
        run = minimize(WELLS, (x, 0.0), rate=0.04)
        print(
            f"Two wells | start={x:g}  end={run.points[-1][0]:.5f}  value={run.losses[-1]:.5f}  stop={run.reason}"
        )


def constrained() -> None:
    for b, eq in ((4, True), (4, False), (9, False), (10, False), (10, True)):
        model = Allocation(b, eq)
        result = model.solve()
        steps, trial = model.iterate()
        if not (result.verified() and trial.verified()):
            raise ArithmeticError("Check primal and dual residuals.")
        rule = "=" if eq else "<="
        print(
            f"Budget {rule:2s} {b:2d}  best={fmt(result.point)}  multiplier={result.multiplier:g}  cost={result.cost:g}  gap={result.gap:.1e}  iterative steps={steps}"
        )
    for norm in (1, 2):
        steps, p = projected_fit((3.0, 2.0), norm)
        print(f"L{norm} ball | best={fmt(p)}  projected steps={steps}")


if __name__ == "__main__":
    geometry()
    methods()
    constrained()
