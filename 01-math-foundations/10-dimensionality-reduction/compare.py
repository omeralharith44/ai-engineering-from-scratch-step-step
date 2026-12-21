"""Verify the small implementation first, then measure MNIST compression."""

import numpy as np
from dataset import CACHE, mnist
from main import LATENCIES, rings
from pca import PCA, rbf_scores
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA as LibraryPCA
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def compare_small() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(size=(500, 2))
    x = np.column_stack([base, base[:, 0] + 2 * base[:, 1] + rng.normal(0, 0.1, 500)])
    for rows, k in ((np.asarray(LATENCIES, dtype=float), 1), (x, 2)):
        model = PCA.fit(rows.tolist())
        scores = model.transform(rows.tolist(), k)
        restored = np.asarray(model.inverse_transform(scores))
        reference = LibraryPCA(n_components=k, svd_solver="full").fit(rows)
        np.testing.assert_allclose(
            model.variances[:k], reference.explained_variance_, atol=1e-10
        )
        baseline = reference.inverse_transform(reference.transform(rows))
        np.testing.assert_allclose(restored, baseline, atol=1e-10)
        print(
            f"{rows.shape[1]}D -> {k}D | retained={model.explained(k):.6f}  max reconstruction difference={np.abs(restored-baseline).max():.2e}"
        )
    cloud = np.asarray(rings())
    ours = np.asarray(rbf_scores(rings(), 0.5))
    library = KernelPCA(
        n_components=1, kernel="rbf", gamma=0.5, eigen_solver="dense"
    ).fit_transform(cloud)
    # The sign of a component can change. Compare the whole score Gram matrix.
    np.testing.assert_allclose(ours @ ours.T, library @ library.T, atol=1e-10)
    print("RBF kernel PCA agrees up to axis sign.")


def feature_experiment() -> None:
    print("50 features with five informative columns")
    curves = []
    for redundant in (45, 0):
        x, _ = make_classification(
            n_samples=1000,
            n_features=50,
            n_informative=5,
            n_redundant=redundant,
            random_state=42,
        )
        model = LibraryPCA(svd_solver="full").fit(x)
        cumulative = model.explained_variance_ratio_.cumsum()
        curves.append(cumulative)
        print(
            f"redundant={redundant:2}  first five={cumulative[4]:.4%}  k95={np.searchsorted(cumulative,0.95)+1}"
        )
    np.save(CACHE / "variance.npy", np.array(curves))


def reconstruct(x: np.ndarray) -> None:
    mean = x.mean(axis=0)
    centered = x - mean
    values, vectors = np.linalg.eigh(centered.T @ centered / (len(x) - 1))
    values, vectors = values[::-1], vectors[:, ::-1]
    curve = values.cumsum() / values.sum()
    print(
        f"MNIST | normalized pixels | first 5000 training images | k95={np.searchsorted(curve,0.95)+1}"
    )
    reference = LibraryPCA(n_components=2, svd_solver="full").fit(x)
    np.testing.assert_allclose(reference.explained_variance_, values[:2], rtol=1e-10)
    np.testing.assert_allclose(
        reference.components_.T @ reference.components_,
        vectors[:, :2] @ vectors[:, :2].T,
        atol=1e-10,
    )
    examples = {"original": x[:6], "curve": curve}
    for k in (2, 10, 50, 200):
        basis = vectors[:, :k]
        scores = centered @ basis
        restored = scores @ basis.T + mean
        error = np.mean((x - restored) ** 2)
        theoretical = (len(x) - 1) / x.size * values[k:].sum()
        np.testing.assert_allclose(error, theoretical, atol=1e-12)
        examples[f"k{k}"] = restored[:6]
        print(f"k={k:3}  retained={curve[k-1]:.4%}  MSE={error:.8f}")
    np.savez_compressed(CACHE / "reconstructed.npz", **examples)


def evaluate(x: np.ndarray, y: np.ndarray) -> None:
    dev, test = train_test_split(
        np.arange(len(x)), test_size=1000, stratify=y, random_state=42
    )
    train, val = train_test_split(dev, test_size=800, stratify=y[dev], random_state=42)
    print("Classifier | 3200 train, 800 validation, 1000 final test")
    components = (10, 30, 50, 100, 200, x.shape[1])
    projection = LibraryPCA(n_components=200, svd_solver="full").fit(x[train])
    train_scores = projection.transform(x[train])
    validation_scores = projection.transform(x[val])
    results = {}
    for k in components:
        if k == x.shape[1]:
            a, b = x[train], x[val]
        else:
            a, b = train_scores[:, :k], validation_scores[:, :k]
        model = LogisticRegression(max_iter=1000, random_state=42).fit(a, y[train])
        results[k] = model.score(b, y[val])
        print(f"k={k:3}  validation={results[k]:.3%}")
    best = max(results, key=results.get)
    a, b = x[dev], x[test]
    if best != x.shape[1]:
        fitted = LibraryPCA(n_components=best, svd_solver="full").fit(a)
        a, b = fitted.transform(a), fitted.transform(b)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(a, y[dev])
    print(
        f"Selected k={best}  refit on {len(dev)}  held-out accuracy={model.score(b,y[test]):.3%}"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare_small()
        pixels, labels = mnist()
        feature_experiment()
        reconstruct(pixels)
        evaluate(pixels, labels)
