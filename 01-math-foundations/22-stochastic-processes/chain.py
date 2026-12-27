"""Finite-state dynamics with row distributions and explicit randomness."""

import math
from collections import Counter
from collections.abc import Sequence
from random import Random

Vector = tuple[float, ...]


def count(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer.")


def probabilities(row: Sequence[float], size: int) -> Vector:
    values = tuple(map(float, row))
    if len(values) != size or any(not 0 <= x <= 1 for x in values):
        raise ValueError("Expected one probability per state.")
    total = math.fsum(values)
    if abs(total - 1) > 1e-12:
        raise ValueError("Probabilities must sum to one.")
    return tuple(x / total for x in values)


def total_variation(a: Sequence[float], b: Sequence[float]) -> float:
    return 0.5 * math.fsum(abs(x - y) for x, y in zip(a, b, strict=True))


class Chain:
    def __init__(self, rows: Sequence[Sequence[float]]):
        self.size = len(rows)
        if not self.size:
            raise ValueError("A chain needs at least one state.")
        self.rows = tuple(probabilities(row, self.size) for row in rows)

    def point(self, state: int) -> Vector:
        count(state)
        if state >= self.size:
            raise ValueError("Unknown state.")
        return tuple(float(i == state) for i in range(self.size))

    def advance(self, law: Sequence[float]) -> Vector:
        """Marginalize over every possible source state."""
        current = probabilities(law, self.size)
        return tuple(
            math.fsum(p * row[j] for p, row in zip(current, self.rows, strict=True))
            for j in range(self.size)
        )

    def after(self, state: int, steps: int) -> Vector:
        count(steps)
        law = self.point(state)
        for _ in range(steps):
            law = self.advance(law)
        return law

    def power_limit(
        self, start: int, *, tol: float = 1e-13, limit: int = 1000
    ) -> Vector:
        """Find an approximate fixed point from one start. Uniqueness is separate."""
        count(limit)
        if not 0 < tol < 1:
            raise ValueError("Use a tolerance between zero and one.")
        current = self.point(start)
        for _ in range(limit):
            updated = self.advance(current)
            if total_variation(updated, current) <= tol:
                return updated
            current = updated
        raise ArithmeticError("No fixed point reached within the iteration limit.")

    def mixing_time(
        self, stationary: Sequence[float], epsilon: float, limit: int = 1000
    ) -> int | None:
        """First time the worst point start meets the total variation threshold."""
        count(limit)
        target = probabilities(stationary, self.size)
        if not 0 < epsilon < 1 or total_variation(target, self.advance(target)) > 1e-11:
            raise ValueError("Provide a stationary target and a valid threshold.")
        laws = [self.point(i) for i in range(self.size)]
        for t in range(limit + 1):
            if max(total_variation(law, target) for law in laws) <= epsilon:
                return t
            laws = [self.advance(law) for law in laws]
        return None

    def path(self, start: int, steps: int, rng: Random) -> list[int]:
        """Include the start. A zero-probability endpoint is never selected."""
        self.point(start)
        count(steps)
        states = [start]
        for _ in range(steps):
            row = self.rows[states[-1]]
            u = rng.random()
            cumulative = 0.0
            for j, weight in enumerate(row):
                cumulative += weight
                if u < cumulative:
                    states.append(j)
                    break
            else:
                states.append(max(j for j, w in enumerate(row) if w))
        return states


def word_model(sentences: Sequence[str]) -> tuple[list[str], Chain]:
    """Keep sentence boundaries explicit. The end state is absorbing."""
    pairs: dict[str, Counter[str]] = {
        "<start>": Counter(),
        "<end>": Counter({"<end>": 1}),
    }
    for sentence in sentences:
        tokens = sentence.split()
        if not tokens or {"<start>", "<end>"}.intersection(tokens):
            raise ValueError("Use nonempty sentences without reserved tokens.")
        sequence = ["<start>", *tokens, "<end>"]
        for a, b in zip(sequence, sequence[1:]):
            pairs.setdefault(a, Counter())[b] += 1
    if not pairs["<start>"]:
        raise ValueError("Provide at least one sentence.")
    words = list(pairs)
    return words, Chain(
        [[row[w] / row.total() for w in words] for row in pairs.values()]
    )
