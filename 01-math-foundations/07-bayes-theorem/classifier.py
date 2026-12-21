"""Multinomial Naive Bayes for short messages using only standard Python."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

SHORT_LIMIT = 2


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def log_mass(p: float) -> float:
    return math.log(p) if p > 0 else -math.inf


class TicketClassifier:
    """Fit one fixed vocabulary from (label, text) pairs."""

    def __init__(self, examples: Iterable[tuple[str, str]], smoothing: float = 1.0):
        if not math.isfinite(smoothing) or smoothing < 0:
            raise ValueError("Smoothing must be finite and nonnegative.")
        self.smoothing = smoothing
        self.documents: Counter[str] = Counter()
        self.words: dict[str, Counter[str]] = defaultdict(Counter)
        self.totals: Counter[str] = Counter()
        self.short: Counter[str] = Counter()
        self.vocabulary: set[str] = set()
        for label, text in examples:
            tokens = tokenize(text)
            if not label.strip() or not tokens:
                raise ValueError("Each example needs a label and at least one token.")
            self.documents[label] += 1
            self.words[label].update(tokens)
            self.totals[label] += len(tokens)
            self.short[label] += len(tokens) <= SHORT_LIMIT
            self.vocabulary.update(tokens)
        if not self.documents:
            raise ValueError("Provide at least one labeled example.")
        self.labels = tuple(sorted(self.documents))
        self.size = self.documents.total()

    def token_probability(self, token: str, label: str) -> float:
        if token not in self.vocabulary or label not in self.documents:
            raise ValueError("Expected a known token and class.")
        k = self.smoothing
        return (self.words[label][token] + k) / (
            self.totals[label] + k * len(self.vocabulary)
        )

    def length_probability(self, short: bool, label: str) -> float:
        if label not in self.documents:
            raise ValueError("Unknown class.")
        total = self.documents[label]
        count = self.short[label] if short else total - self.short[label]
        return (count + self.smoothing) / (total + 2 * self.smoothing)

    def top_tokens(self, label: str, n: int = 3) -> list[tuple[str, float]]:
        if n < 0:
            raise ValueError("Use a nonnegative limit.")
        values = [(w, self.token_probability(w, label)) for w in self.vocabulary]
        return sorted(values, key=lambda pair: (-pair[1], pair[0]))[:n]

    def log_scores(self, text: str, *, use_length: bool = False) -> dict[str, float]:
        tokens = tokenize(text)
        known = Counter(word for word in tokens if word in self.vocabulary)
        scores = {}
        for label in self.labels:
            prior = self.documents[label] / self.size
            score = math.log(prior) + math.fsum(
                count * log_mass(self.token_probability(word, label))
                for word, count in known.items()
            )
            if use_length and tokens:
                score += log_mass(
                    self.length_probability(len(tokens) <= SHORT_LIMIT, label)
                )
            scores[label] = score
        return scores

    def probabilities(self, text: str, *, use_length: bool = False) -> dict[str, float]:
        scores = self.log_scores(text, use_length=use_length)
        peak = max(scores.values())
        if peak == -math.inf:
            raise ValueError("All classes give zero mass. Try positive smoothing.")
        weights = {label: math.exp(s - peak) for label, s in scores.items()}
        total = math.fsum(weights.values())
        return {label: w / total for label, w in weights.items()}

    def predict(self, text: str, *, use_length: bool = False) -> str:
        probabilities = self.probabilities(text, use_length=use_length)
        return max(probabilities, key=probabilities.__getitem__)
