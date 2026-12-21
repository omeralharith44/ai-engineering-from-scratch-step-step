"""Run the optimizer lab without external packages."""

import argparse
from functools import partial

from experiments import (
    METHODS,
    STEPS,
    Trace,
    fit_rate,
    probability,
    quadratic,
    run,
    saddle,
    schedules,
)
from optimizers import adam, gd, momentum


def report(name: str, trace: Trace) -> None:
    if trace.stopped_at is not None:
        print(
            f"{name:<18} stopped at attempted update {trace.stopped_at} (divergence guard)"
        )
        return
    first = trace.first_below(1e-4)
    stable = trace.stayed_below(1e-4)
    hit = trace.first_below(1e-2)

    def show(step: int | None) -> str:
        return "-" if step is None else str(step)

    print(
        f"{name:<18} {trace.final.loss:11.4e} {show(hit):>7} {show(first):>7} "
        f"{show(stable):>7} {trace.increases:>6}"
    )


def heading() -> None:
    print("Method              Final loss   <1e-2   <1e-4    Stay  Rises")


def summary() -> None:
    print(f"Rosenbrock | start (-1, 1) | loss 4 | {STEPS} updates")
    heading()
    for name, update, rate in METHODS:
        report(f"{name} {rate:g}", run(update, rate))
    report("Adam step decay", run(adam, schedules(0.01)["step"]))
    print("Seven successes in ten | 80 epochs | learning rate 0.5")
    for batch in (10, 2, 1):
        trace = fit_rate(batch)
        p = probability(trace.final.weights[0])
        print(
            f"Batch {batch:2d} | updates {len(trace.points)-1:3d} | p {p:.6f} | full loss {trace.final.loss:.6f} | rises {trace.increases}"
        )


def details() -> None:
    print("Quadratic | first five weights including the start")
    for rate in (0.01, 1 / 18, 0.1, 1 / 9, 0.12):
        path = run(gd, rate, objective=quadratic, start=(1.0,), steps=4)
        print(f"{rate:.6f} |", " ".join(f"{p.weights[0]:.5f}" for p in path.points))
    print("GD rate sweep")
    heading()
    for rate in (0.0001, 0.0005, 0.001, 0.005, 0.01):
        report(f"GD {rate:g}", run(gd, rate))
    print("Momentum sweep | learning rate 0.0001")
    heading()
    for beta in (0, 0.5, 0.9, 0.99):
        report(f"beta {beta:g}", run(partial(momentum, beta=beta), 0.0001))
    for name, update, peak in (("GD", gd, 0.001), ("Adam", adam, 0.01)):
        print(f"{name} schedules | peak {peak:g}")
        heading()
        for schedule, rate in schedules(peak).items():
            report(schedule, run(update, rate))
    decay = schedules()["exponential"]
    print(f"Exponential | rate[0] {decay(0):.9f} | rate[1000] {decay(1000):.9f}")
    print("Saddle | 200 updates | rate 0.01")
    for name, update, _ in METHODS:
        values = []
        for start in ((0.0, 0.0), (0.01, 0.01)):
            path = run(
                update, 0.01, objective=saddle, start=start, steps=200, limit=None
            )
            values.append(path.final.weights[1])
        print(
            f"{name:<10} | y from origin {values[0]:.6f} | y from offset {values[1]:.6f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Run the sweeps and saddle comparison."
    )
    args = parser.parse_args()
    summary()
    if args.details:
        details()
