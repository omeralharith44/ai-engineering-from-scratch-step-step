"""One sampling decision can change a latency estimate or the next token."""

import math
import random
from collections.abc import Iterator
from statistics import fmean

from decoding import (
    LOGITS,
    WORDS,
    categorical,
    distribution,
    gumbel_noise,
    relaxed,
    reparameterize,
    soft_gradient,
)
from sampling import importance, normal_pair, positive_count, uniform


def replay(
    rng: random.Random, n: int, slow_share: float = 0.5
) -> Iterator[tuple[float, float]]:
    """The service sees 10% slow requests. Both groups share uniform jitter."""
    positive_count(n)
    if not 0 < slow_share < 1:
        raise ValueError("Both request types need positive sampling probability.")
    for _ in range(n):
        slow = rng.random() < slow_share
        latency = (120 if slow else 20) + uniform(rng, -10, 10)
        weight = 0.1 / slow_share if slow else 0.9 / (1 - slow_share)
        yield latency, weight


def stratified_latency(rng: random.Random, n: int) -> float:
    """Deliberately allocate half of the replay to each type and restore traffic shares."""
    positive_count(n)
    if n % 2:
        raise ValueError("Use an even replay size for equal allocation.")
    fast = fmean(uniform(rng, 10, 30) for _ in range(n // 2))
    slow = fmean(uniform(rng, 110, 130) for _ in range(n // 2))
    return 0.9 * fast + 0.1 * slow


def traffic_demo() -> None:
    n = 10000
    result = importance(replay(random.Random(16), n))
    print("Request latency | service mix 90/10 | replay probabilities 50/50")
    print(
        f"Exact=30.000 ms  raw={result.raw:.3f}  weighted={result.weighted:.3f}  self-normalized={result.normalized:.3f}"
    )
    print(
        f"Weight ESS={result.ess:.1f} of {n}  fixed strata={stratified_latency(random.Random(16),n):.3f} ms"
    )


def strategies() -> dict[str, tuple[float, ...]]:
    return {
        "Greedy": distribution(LOGITS, temperature=0),
        "T=0.7": distribution(LOGITS, temperature=0.7),
        "Top-k=3": distribution(LOGITS, k=3),
        "Top-p=0.9": distribution(LOGITS, p=0.9),
    }


def sequences(probabilities: tuple[float, ...]) -> tuple[tuple[int, ...], ...]:
    """Fixed scores at every position isolate the effect of the decoding rule."""
    runs = []
    for seed in range(5):
        rng = random.Random(100 + seed)
        runs.append(tuple(categorical(probabilities, rng.random()) for _ in range(20)))
    return tuple(runs)


def token_demo() -> None:
    print("Fixed logits | 10 tokens, 5 runs, 20 draws per run")
    print("Rule       kept   P(the)   distinct runs   unique tokens   draw 0.81")
    for name, probs in strategies().items():
        runs = sequences(probs)
        unique = len({i for row in runs for i in row})
        print(
            f"{name:10} {sum(p>0 for p in probs):4}   {probs[0]:.4f}   {len(set(runs)):6}/5       {unique:5}/10         {WORDS[categorical(probs,.81)]}"
        )


def gradient_demo() -> None:
    fixed = reparameterize(2.0, math.log(4.0), -0.5)
    print("Gaussian | z, dz/dmu, dz/dlogvar =", fixed)
    rng = random.Random(8)
    epsilon = normal_pair(rng)[0]
    print(
        f"Gaussian | sampled epsilon={epsilon:.4f}  z={reparameterize(2.,math.log(4.),epsilon)[0]:.4f}"
    )
    noise = tuple(gumbel_noise(rng) for _ in range(3))
    for tau in (1.0, 0.2):
        hard, soft = relaxed(LOGITS[:3], noise, tau)
        grad = soft_gradient(soft, (1.0, 2.0, 3.0), tau)
        print(
            f"Gumbel | tau={tau:g}  hard={hard.index(1.)}  soft={tuple(round(x,7) for x in soft)}  gradient sum={math.fsum(grad):.1e}"
        )


if __name__ == "__main__":
    traffic_demo()
    token_demo()
    gradient_demo()
