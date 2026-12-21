"""Trace a synthetic request log, a routing classifier and independent draws."""

import argparse
import math
import random
from statistics import fmean, pstdev

from probability import (
    bernoulli_pmf,
    categorical_pmf,
    conditional,
    independent,
    marginals,
    moments,
    normal_interval,
    normal_pdf,
    poisson_pmf,
    uniform_pdf,
)
from sampling import (
    bernoulli,
    categorical,
    exponential,
    normal,
    sample_means,
    uniform,
    waiting_histogram,
)
from scoring import cross_entropy, log_softmax, most_likely, softmax

# Cache hit and miss by fast and slow. Every request has equal weight.
COUNTS = ((76, 4), (10, 10))
LOGITS = (1002.0, 1001.0, 1000.0)
COURSE_LOGITS = (2.0, 0.5, -1.0, 3.0, 0.1)
SIZES = (1, 2, 5, 30)
REPEATS = 10_000
SEED = 42


def request_table() -> list[list[float]]:
    total = sum(sum(row) for row in COUNTS)
    return [[count / total for count in row] for row in COUNTS]


def requests() -> None:
    table = request_table()
    cache, speed = marginals(table)
    hit = conditional(table[0][1], cache[0])
    miss = conditional(table[1][1], cache[1])
    print(f"Slow | all {speed[1]:.0%} | hit {hit:.0%} | miss {miss:.0%}")
    print(f"Cache and speed independent: {independent(table)}")
    mean, var = moments([0, 100], speed)
    print(
        f"Penalty | mean {mean:.2f} ms | variance {var:.2f} ms^2 | SD {math.sqrt(var):.2f} ms"
    )
    density = uniform_pdf(0.2, 0, 0.5)
    print(
        f"Uniform jitter | density {density:.1f}/s | P(0.1 to 0.2 s) {density * (0.2 - 0.1):.1%}"
    )
    print(f"Normal noise | P(within one SD) {normal_interval(-1, 1, 0, 1):.4%}")
    print(f"Poisson arrivals | P(three in one second) {poisson_pmf(3, 2):.6f}")


def classifier() -> None:
    probabilities = softmax(LOGITS)
    print("Route probabilities | " + " ".join(f"{p:.6f}" for p in probabilities))
    print(
        f"Loss | target 0 {cross_entropy(LOGITS, 0):.6f} | target 1 {cross_entropy(LOGITS, 1):.6f}"
    )
    extreme = [0.0, -1000.0]
    print(
        f"Rare target | probability {softmax(extreme)[1]:.1f} | loss {cross_entropy(extreme, 1):.1f}"
    )


def details() -> None:
    print(f"Bernoulli | P(fast) {bernoulli_pmf(0, 0.14):.2f}")
    print(f"Categorical | P(route 0) {categorical_pmf(0, softmax(LOGITS)):.6f}")
    print(f"Standard normal | density at zero {normal_pdf(0, 0, 1):.6f}")
    queues = [0.4, 0.2, 0.1, 0.1, 0.1, 0.1]
    shards = [0.1, 0.1, 0.1, 0.2, 0.2, 0.3]
    table = [[q * s for s in shards] for q in queues]
    for name, weights in zip(("Queue", "Shard"), marginals(table)):
        print(name + " | " + " ".join(f"{p:.2f}" for p in weights))
    print(f"Queue and shard independent: {independent(table)}")
    try:
        math.exp(max(LOGITS))
    except OverflowError:
        print(f"Naive exp(1002) overflowed | exp(102) {math.exp(102):.4e}")
    print("Log probabilities | " + " ".join(f"{v:.6f}" for v in log_softmax(LOGITS)))
    print(f"Course example | target 3 | loss {cross_entropy(COURSE_LOGITS, 3):.9f}")
    for n in (50, 200):
        paths = [[math.log(p)] * n for p in (0.005, 0.01)]
        best = most_likely(paths)
        print(
            f"{n} tokens | best {best.index} | log P {best.log_probability:.4f} | P {best.probability:.2e}"
        )

    rng = random.Random(SEED)
    print(f"Uniform jitter | first draw {uniform(0, 0.5, rng):.5f} s")
    print(
        f"Sample slow rate | {fmean(bernoulli(0.14, rng) for _ in range(REPEATS)):.4f}"
    )
    routes = categorical(softmax(LOGITS), REPEATS, rng)
    print("Route counts |", [routes.count(i) for i in range(len(LOGITS))])
    noise = [normal(0, 1, rng) for _ in range(REPEATS)]
    print(f"Normal noise | mean {fmean(noise):.4f} | SD {pstdev(noise):.4f}")
    waits = [exponential(2, rng) for _ in range(REPEATS)]
    print(f"Waiting time | mean {fmean(waits):.4f} s | expected 0.5000 s")
    print("Waiting time histogram | upper bound (s) | observed mass | exact mass")
    for upper, frequency, area in waiting_histogram(2, REPEATS, SEED):
        print(f"{upper:6.2f} | {frequency:.4f} | {area:.4f}")
    print("Means of uniform draws | n | center | observed SD | theoretical SD")
    for n in SIZES:
        draws = sample_means(n, REPEATS, SEED)
        print(
            f"{n:2} | {fmean(draws):.4f} | {pstdev(draws):.4f} | {1/math.sqrt(12*n):.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Show sampling and numerical checks."
    )
    args = parser.parse_args()
    requests()
    classifier()
    if args.details:
        details()


if __name__ == "__main__":
    main()
