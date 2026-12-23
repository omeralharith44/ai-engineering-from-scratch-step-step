"""Seeded checks for direct draws, integration, stratification and Markov chains."""

import math
from random import Random
from statistics import fmean, median, pstdev

from chains import (
    Chain,
    conditional,
    correlated,
    correlation,
    gibbs,
    lag_one,
    log_target,
    metropolis,
)
from sampling import (
    BETA_PEAK,
    Rejection,
    beta_density,
    cauchy_quantile,
    estimate_pi,
    exponential_quantile,
    integral,
    open_unit,
    reject_uniform,
)

SCALES = (0.05, 1.0, 6.0)
SIZES = (1000, 10000, 100000)
REPEATS = 32


def direct_draws() -> tuple[tuple[float, ...], Rejection]:
    rng = Random(16)
    cauchy = tuple(cauchy_quantile(open_unit(rng)) for _ in range(10000))
    beta = reject_uniform(rng, beta_density, 0, 1, BETA_PEAK, 10000)
    return cauchy, beta


def direct_demo() -> None:
    cauchy, beta = direct_draws()
    tail = fmean(abs(x) > 10 for x in cauchy)
    print(
        f"Cauchy | median={median(cauchy):.4f}  P(abs(X)>10)={tail:.4f}  theory={1-2*math.atan(10)/math.pi:.4f}"
    )
    print(
        f"Beta(2,5) | mean={fmean(beta.samples):.4f}  proposals={beta.attempts}  acceptance={beta.rate:.4f}  theory={1/BETA_PEAK:.4f}"
    )
    rng = Random(28)
    exp = fmean(exponential_quantile(rng.random(), 1 / 40) for _ in range(10000))
    print(f"Exponential | mean={exp:.3f} ms  theory=40 ms")
    truncated = reject_uniform(rng, lambda x: math.exp(-x * x / 2), -1, 2, 1.0, 5000)
    print(
        f"Truncated normal [-1,2] | mean={fmean(truncated.samples):.4f}  acceptance={truncated.rate:.4f}"
    )


def convergence() -> tuple[tuple[int, float, float, float], ...]:
    results = []
    for n in SIZES:
        runs = [
            integral(Random(seed), math.sin, 0.0, math.pi, n) for seed in range(REPEATS)
        ]
        observed = math.sqrt(fmean((v - 2) ** 2 for v in runs))
        theory = math.sqrt((math.pi**2 / 2 - 4) / n)
        results.append((n, runs[0], observed, theory))
    return tuple(results)


def integration_demo() -> None:
    print(
        f"Quarter circle | n=100000  pi estimate={estimate_pi(Random(91),100000):.5f}"
    )
    print(f"Integral of sin on [0, pi] | exact=2  seeds={REPEATS}")
    print("      n    seed 0      RMSE    theory")
    for n, first, rmse, theory in convergence():
        print(f"{n:7}  {first:.6f}  {rmse:.6f}  {theory:.6f}")
    for stratified in (False, True):
        trials = [
            integral(Random(i), math.sin, 0.0, math.pi, 100, stratified=stratified)
            for i in range(400)
        ]
        print(
            f"100 points | stratified={stratified!s:5}  SD across 400 estimates={pstdev(trials):.6f}"
        )


def walk(scale: float) -> Chain:
    return metropolis(
        Random(37), log_target, 12000, scale=scale, warmup=2000, start=(1.0, 3.0)
    )


def chain_demo() -> None:
    print("2D target | 2000 warmup, 12000 retained states")
    for scale in SCALES:
        chain = walk(scale)
        share = fmean(x > y for x, y in chain.states)
        print(
            f"MH scale={scale:4g} | accept={chain.rate:.4f}  lag1(x-y)={lag_one(chain.states):.4f}  P(x>y)={share:.4f}"
        )
    path = gibbs(Random(37), conditional, 12000, warmup=2000)
    print(
        f"Gibbs target  | lag1(x-y)={lag_one(path):.4f}  P(x>y)={fmean(x>y for x,y in path):.4f}"
    )
    gaussian = gibbs(Random(65), correlated(0.8), 12000, warmup=2000)
    print(f"Gibbs Gaussian | correlation={correlation(gaussian):.4f}  target=0.8")


if __name__ == "__main__":
    direct_demo()
    integration_demo()
    chain_demo()
