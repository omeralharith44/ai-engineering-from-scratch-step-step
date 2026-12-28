"""Linear regression using the Python standard library."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from statistics import fmean, pstdev

Vector = tuple[float, ...]
Matrix = Sequence[Sequence[float]]


def finite(x: float) -> float:
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError("Expected a finite number.")
    return float(x)


def check_rows(X: Matrix) -> int:
    if not X or not X[0]:
        raise ValueError("Provide a nonempty matrix.")
    width = len(X[0])
    for row in X:
        if len(row) != width:
            raise ValueError("Feature widths must agree.")
        for x in row:
            finite(x)
    return width


def check_pairs(X: Matrix, y: Sequence[float]) -> int:
    if len(X) != len(y):
        raise ValueError("Provide one target per row.")
    for target in y:
        finite(target)
    return check_rows(X)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return fsum(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class LinearModel:
    weights: Vector
    bias: float

    def __post_init__(self) -> None:
        if not isinstance(self.weights, tuple) or not self.weights:
            raise ValueError("Provide a tuple of weights.")
        for value in (*self.weights, self.bias):
            finite(value)

    def predict_one(self, row: Sequence[float]) -> float:
        values = tuple(finite(x) for x in row)
        return finite(dot(self.weights, values) + self.bias)

    def predict(self, X: Matrix) -> list[float]:
        return [self.predict_one(row) for row in X]


@dataclass(frozen=True)
class Metrics:
    mse: float
    mae: float
    r2: float | None

    @property
    def rmse(self) -> float:
        return sqrt(self.mse)


def evaluate(y: Sequence[float], predictions: Sequence[float]) -> Metrics:
    """Keep R-squared undefined when the target has no variation."""
    if not y or len(y) != len(predictions):
        raise ValueError("Expected equally sized, nonempty targets and predictions.")
    errors = [finite(p) - finite(t) for t, p in zip(y, predictions, strict=True)]
    sse = finite(dot(errors, errors))
    mean = fmean(y)
    total = finite(fsum((t - mean) ** 2 for t in y))
    r2 = 1 - sse / total if total and min(y) != max(y) else None
    return Metrics(sse / len(y), fmean(map(abs, errors)), r2)


@dataclass(frozen=True)
class Step:
    epoch: int
    model: LinearModel
    mse: float
    objective: float
    dw: Vector
    db: float


def _measure(
    model: LinearModel, X: Matrix, y: Sequence[float], l2: float, epoch: int
) -> Step:
    """Evaluate the loss and both derivatives at the same parameter values."""
    errors = [
        dot(model.weights, row) + model.bias - target
        for row, target in zip(X, y, strict=True)
    ]
    n = len(y)
    mse = finite(dot(errors, errors) / n)
    penalty = l2 * dot(model.weights, model.weights) if l2 else 0.0
    slopes = []
    for j, w in enumerate(model.weights):
        weighted_error = fsum(e * row[j] for e, row in zip(errors, X, strict=True))
        slopes.append(finite(2 * weighted_error / n + 2 * l2 * w))
    db = finite(2 * fsum(errors) / n)
    return Step(epoch, model, mse, finite(mse + penalty), tuple(slopes), db)


def measure(
    model: LinearModel, X: Matrix, y: Sequence[float], *, l2: float = 0.0
) -> Step:
    check_pairs(X, y)
    if finite(l2) < 0:
        raise ValueError("The penalty must be nonnegative.")
    return _measure(model, X, y, l2, 0)


def fit(
    X: Matrix,
    y: Sequence[float],
    *,
    rate: float,
    epochs: int,
    l2: float = 0.0,
    history: list[Step] | None = None,
) -> LinearModel:
    """Full-batch descent. Epoch zero records the initial zero model."""
    width = check_pairs(X, y)
    if finite(rate) <= 0 or finite(l2) < 0:
        raise ValueError("Use a positive learning rate and nonnegative penalty.")
    if type(epochs) is not int or epochs < 0:
        raise ValueError("Epochs must be a nonnegative integer.")
    model = LinearModel((0.0,) * width, 0.0)
    for epoch in range(epochs + 1):
        step = _measure(model, X, y, l2, epoch)
        if history is not None:
            history.append(step)
        if epoch == epochs:
            break
        weights = tuple(
            w - rate * grad for w, grad in zip(model.weights, step.dw, strict=True)
        )
        model = LinearModel(weights, model.bias - rate * step.db)
    return model


def fit_line(x: Sequence[float], y: Sequence[float]) -> LinearModel:
    """Direct least squares for one nonconstant input column."""
    check_pairs([(v,) for v in x], y)
    x_mean, y_mean = fmean(x), fmean(y)
    centered = [v - x_mean for v in x]
    spread = dot(centered, centered)
    if min(x) == max(x) or spread == 0:
        raise ValueError("A constant feature cannot identify a unique slope.")
    slope = dot(centered, [t - y_mean for t in y]) / spread
    return LinearModel((slope,), y_mean - slope * x_mean)


@dataclass(frozen=True)
class Standardizer:
    means: Vector
    scales: Vector

    @classmethod
    def fit(cls, X: Matrix) -> "Standardizer":
        check_rows(X)
        means, scales = [], []
        for column in zip(*X, strict=True):
            means.append(fmean(column))
            scales.append(pstdev(column) or 1.0)
        return cls(tuple(means), tuple(scales))

    def transform(self, X: Matrix) -> list[Vector]:
        return [
            tuple(
                finite((finite(v) - mean) / scale)
                for v, mean, scale in zip(row, self.means, self.scales, strict=True)
            )
            for row in X
        ]

    def raw_model(self, model: LinearModel) -> LinearModel:
        """Absorb the input transformation into weights in the original units."""
        weights = tuple(w / s for w, s in zip(model.weights, self.scales, strict=True))
        return LinearModel(weights, model.bias - dot(weights, self.means))


def powers(x: Sequence[float], degree: int) -> list[Vector]:
    if type(degree) is not int or degree < 1:
        raise ValueError("Use a positive integer degree.")
    return [tuple(finite(finite(v) ** j) for j in range(1, degree + 1)) for v in x]
