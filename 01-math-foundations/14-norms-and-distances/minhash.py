"""Estimate Jaccard overlap by taking minima under shared random permutations."""

import math
import random
from dataclasses import dataclass
from itertools import combinations

from comparisons import jaccard

Tags = frozenset[int]
Signature = tuple[int, ...]
SIZES = (50, 100, 200)


def sample_sets() -> tuple[Tags, ...]:
    """Five overlapping tag pools with extra background terms."""
    rng = random.Random(41)
    data = []
    for i in range(100):
        start = 16 * (i % 5)
        group = rng.sample(range(start, start + 32), 16)
        extra = rng.sample(range(128), 8)
        data.append(frozenset(group + extra))
    return tuple(data)


def signatures(rows: tuple[Tags, ...], count: int, seed: int) -> tuple[Signature, ...]:
    """Every set uses the same permutations of the same finite universe."""
    if type(count) is not int or count < 1:
        raise ValueError("At least one permutation is required.")
    universe = sorted(set().union(*rows))
    empty = len(universe)
    rng = random.Random(seed)
    result = [[] for _ in rows]
    for _ in range(count):
        rng.shuffle(universe)
        rank = {item: i for i, item in enumerate(universe)}
        for tags, signature in zip(rows, result, strict=True):
            signature.append(min((rank[x] for x in tags), default=empty))
    return tuple(map(tuple, result))


def estimate(a: Signature, b: Signature) -> float:
    if not a or len(a) != len(b):
        raise ValueError("Use two equally long, nonempty signatures.")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


@dataclass(frozen=True)
class Trial:
    count: int
    exact: tuple[float, ...]
    estimates: tuple[float, ...]

    @property
    def mae(self) -> float:
        return math.fsum(
            abs(a - b) for a, b in zip(self.exact, self.estimates, strict=True)
        ) / len(self.exact)

    @property
    def rmse(self) -> float:
        return math.sqrt(
            math.fsum(
                (a - b) ** 2 for a, b in zip(self.exact, self.estimates, strict=True)
            )
            / len(self.exact)
        )

    @property
    def predicted_rmse(self) -> float:
        return math.sqrt(
            math.fsum(j * (1 - j) for j in self.exact) / (len(self.exact) * self.count)
        )


def study() -> tuple[Trial, ...]:
    rows = sample_sets()
    pairs = tuple(combinations(range(len(rows)), 2))
    truth = tuple(jaccard(rows[i], rows[j]) for i, j in pairs)
    sketches = signatures(rows, max(SIZES), seed=77)
    trials = []
    for size in SIZES:
        prefix = [s[:size] for s in sketches]
        results = tuple(estimate(prefix[i], prefix[j]) for i, j in pairs)
        trials.append(Trial(size, truth, results))
    return tuple(trials)


if __name__ == "__main__":
    trials = study()
    print(
        f"MinHash | 100 sets | {len(trials[0].exact)} distinct pairs | shared prefixes"
    )
    print("Permutations      MAE     RMSE    sqrt(expected MSE)")
    for trial in trials:
        print(
            f"{trial.count:12}  {trial.mae:.5f}  {trial.rmse:.5f}     {trial.predicted_rmse:.5f}"
        )
