"""Verify the same unscaled Euclidean rule with NumPy and scikit-learn."""

import numpy as np
from centroid import Matrix, NearestCentroid, accuracy
from experiments import QUERY, Batch, hand_data, label_baselines, sample
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestCentroid as LibraryCentroid


def numpy_predict(
    X: np.ndarray, y: np.ndarray, queries: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.unique(y)
    centers = np.stack([X[y == c].mean(axis=0) for c in labels])
    offsets = queries[:, None, :] - centers[None, :, :]
    squared = (offsets**2).sum(axis=2)
    return labels, centers, labels[squared.argmin(axis=1)]


def check(train: Batch, queries: Matrix) -> tuple[list[str], float]:
    X, y = train
    model = NearestCentroid.fit(X, y)
    result = model.predict(queries)
    rows, targets, batch = np.asarray(X), np.asarray(y), np.asarray(queries)
    labels, centers, guesses = numpy_predict(rows, targets, batch)
    library = LibraryCentroid(metric="euclidean", priors="uniform").fit(rows, targets)
    gaps = []
    for names, means, predictions in (
        (labels, centers, guesses),
        (library.classes_, library.centroids_, library.predict(batch)),
    ):
        np.testing.assert_array_equal(names, model.labels)
        np.testing.assert_allclose(means, model.centers, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(predictions, result)
        gaps.append(float(np.max(np.abs(means - model.centers))))
    return result, max(gaps)


def iris_demo() -> None:
    iris = load_iris()
    rows, labels = iris.data, iris.target_names[iris.target]
    X, rest, y, other = train_test_split(
        rows, labels, train_size=90, random_state=61, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        rest, other, test_size=30, random_state=62, stratify=other
    )
    train = ([tuple(row) for row in X.tolist()], y.tolist())
    val, _ = check(train, X_val.tolist())
    test, gap = check(train, X_test.tolist())
    random_score = label_baselines(train[1], y_test.tolist())["random"]
    print("Iris | 3 species, 4 features, 90/30/30")
    print(f"Validation: {accuracy(y_val, val):.2%}  Test: {accuracy(y_test, test):.2%}")
    print(f"Test random: {random_score:.2%}  Largest test fit gap: {gap:.3e}")


if __name__ == "__main__":
    prediction, _ = check(hand_data(), [QUERY, (4, 4)])
    print(f"Hand example / exact tie: {prediction}")
    largest_gap = 0.0
    count = 0
    for i in range(24):
        options = dict(signal=2 + i % 4, noise=i % 3, gap=1 + i % 5)
        training = sample(50, 3000 + 2 * i, **options)
        queries, _ = sample(25, 3001 + 2 * i, **options)
        guesses, delta = check(training, queries)
        count += len(guesses)
        largest_gap = max(largest_gap, delta)
    print(
        f"Matched {count} synthetic predictions. Largest center gap: {largest_gap:.3e}"
    )
    iris_demo()
