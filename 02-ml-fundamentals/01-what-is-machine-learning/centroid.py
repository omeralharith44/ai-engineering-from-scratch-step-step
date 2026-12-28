"""Fit one mean per known class and compare squared Euclidean distances."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite

Vector = tuple[float, ...]
Matrix = Sequence[Sequence[float]]


def vector(row: Sequence[float], width: int) -> Vector:
    """Validate one row before doing any arithmetic."""
    if width == 0 or len(row) != width:
        raise ValueError("Expected a nonempty row of the fitted width.")
    if any(type(x) not in (int, float) or not isfinite(x) for x in row):
        raise ValueError("Features must be finite real numbers.")
    return tuple(float(x) for x in row)


def squared_distance(left: Vector, right: Vector) -> float:
    result = fsum((x - y) ** 2 for x, y in zip(left, right, strict=True))
    if not isfinite(result):
        raise OverflowError("Rescale the features before computing distances.")
    return result


@dataclass(frozen=True)
class NearestCentroid:
    """A fitted snapshot. The first label in alphabetical order wins exact ties."""

    labels: tuple[str, ...]
    centers: tuple[Vector, ...]

    def __post_init__(self) -> None:
        if len(self.labels) < 2 or len(self.labels) != len(self.centers):
            raise ValueError("Expected at least two labels and one center per label.")
        if any(not isinstance(c, str) or not c.strip() for c in self.labels):
            raise ValueError("Labels must be nonempty strings.")
        if tuple(sorted(set(self.labels))) != self.labels:
            raise ValueError("Use unique labels in sorted order.")
        width = len(self.centers[0])
        for center in self.centers:
            if not isinstance(center, tuple):
                raise ValueError("Each center must be a tuple.")
            vector(center, width)
        if not isinstance(self.centers, tuple):
            raise ValueError("Centers must be a tuple.")

    @classmethod
    def fit(cls, X: Matrix, y: Sequence[str]) -> "NearestCentroid":
        """Compute a fresh model. No state is shared across training runs."""
        if len(X) == 0 or len(X) != len(y):
            raise ValueError("Provide one label per training row and at least one row.")
        width = len(X[0])
        totals: dict[str, list[float]] = {}
        counts: Counter[str] = Counter()
        for row, label in zip(X, y, strict=True):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Labels must be nonempty strings.")
            if label not in totals:
                totals[label] = [0.0] * width
            for j, value in enumerate(vector(row, width)):
                totals[label][j] += value
            counts[label] += 1

        labels = tuple(sorted(totals))
        centers = tuple(tuple(total / counts[c] for total in totals[c]) for c in labels)
        return cls(labels, centers)

    def distances_squared(self, row: Sequence[float]) -> dict[str, float]:
        point = vector(row, len(self.centers[0]))
        return {
            label: squared_distance(point, center)
            for label, center in zip(self.labels, self.centers, strict=True)
        }

    def predict_one(self, row: Sequence[float]) -> str:
        distances = self.distances_squared(row)
        return min(self.labels, key=distances.__getitem__)

    def predict(self, X: Matrix) -> list[str]:
        return [self.predict_one(row) for row in X]


def objective(model: NearestCentroid, X: Matrix, y: Sequence[str]) -> float:
    """Total squared distance to each row's *known* class center."""
    if len(X) == 0 or len(X) != len(y) or not set(y).issubset(model.labels):
        raise ValueError("Expected nonempty rows paired with known labels.")
    centers = dict(zip(model.labels, model.centers, strict=True))
    width = len(model.centers[0])
    return fsum(
        squared_distance(vector(row, width), centers[label])
        for row, label in zip(X, y, strict=True)
    )


def accuracy(actual: Sequence[str], predicted: Sequence[str]) -> float:
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Accuracy needs equally sized, nonempty sequences.")
    hits = sum(a == p for a, p in zip(actual, predicted, strict=True))
    return hits / len(actual)
