"""Binary evidence, unknown success rates and Bayesian A/B comparisons."""

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Update:
    joint: float
    alternative: float

    @property
    def evidence(self) -> float:
        return self.joint + self.alternative

    @property
    def posterior(self) -> float:
        return self.joint / self.evidence


def bayes(prior: float, if_true: float, if_false: float) -> Update:
    """Update one hypothesis with P(observation | hypothesis) and its alternative."""
    if not all(0 <= p <= 1 for p in (prior, if_true, if_false)):
        raise ValueError("Expected three probabilities in [0, 1].")
    result = Update(prior * if_true, (1 - prior) * if_false)
    if result.evidence == 0:
        raise ValueError("Cannot condition on an observation with zero probability.")
    return result


def check_counts(successes: int, failures: int) -> None:
    if any(type(n) is not int or n < 0 for n in (successes, failures)):
        raise ValueError("Successes and failures must be nonnegative integers.")


def mle(successes: int, failures: int) -> float:
    check_counts(successes, failures)
    if successes + failures == 0:
        raise ValueError("No observations to estimate a rate.")
    return successes / (successes + failures)


@dataclass(frozen=True)
class BetaRate:
    """A beta distribution over an unknown Bernoulli success probability."""

    alpha: float = 1
    beta: float = 1

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.alpha, self.beta)):
            raise ValueError("Both beta shapes must be finite and positive.")

    def update(self, successes: int, failures: int) -> "BetaRate":
        check_counts(successes, failures)
        return BetaRate(self.alpha + successes, self.beta + failures)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def sd(self) -> float:
        return math.sqrt(self.mean * (1 - self.mean) / (self.alpha + self.beta + 1))

    @property
    def mode(self) -> float:
        """Return the unique MAP estimate, including one-sided boundary cases."""
        a, b = self.alpha, self.beta
        if a > 1 and b > 1:
            return (a - 1) / (a + b - 2)
        if a <= 1 and b >= 1 and a != b:
            return 0.0
        if b <= 1 and a >= 1 and a != b:
            return 1.0
        raise ValueError("This beta density has no unique mode.")

    def draw(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)


@dataclass(frozen=True)
class Comparison:
    probability_b_higher: float
    monte_carlo_se: float
    median_lift: float
    lower_lift: float
    upper_lift: float


def compare_rates(a: BetaRate, b: BetaRate, draws: int, seed: int) -> Comparison:
    """Estimate P(rate B > rate A) and the central 90% interval for relative lift."""
    if type(draws) is not int or draws < 1:
        raise ValueError("The number of draws must be a positive integer.")
    rng = random.Random(seed)
    wins = 0
    lifts = []
    for _ in range(draws):
        sample_a = a.draw(rng)
        sample_b = b.draw(rng)
        if sample_a == 0:
            raise ArithmeticError("A sampled baseline rounded to zero.")
        wins += sample_b > sample_a
        lifts.append((sample_b - sample_a) / sample_a)

    p = wins / draws
    lifts.sort()
    return Comparison(
        p,
        math.sqrt(p * (1 - p) / draws),
        lifts[draws // 2],
        lifts[int(0.05 * draws)],
        lifts[int(0.95 * draws)],
    )
