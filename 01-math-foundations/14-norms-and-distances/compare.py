"""Compare the teaching implementation to independent library calculations on CPU."""

import math
from itertools import combinations

import numpy as np
from comparisons import jaccard_distance, kl, wasserstein
from distances import (
    Mahalanobis,
    cosine_distance,
    covariance,
    distance,
    dot,
    norm,
    top_k,
    unit,
)
from main import ARCHIVE, BASELINE, QUERY, penalties
from minhash import sample_sets
from scipy.spatial import distance as spatial
from scipy.stats import entropy, wasserstein_distance
from sklearn.linear_model import Lasso, Ridge


def vector_checks() -> None:
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(2, 128, 8))
    gaps = []
    for p in (1.0, 2.0, 3.0, 4.0, math.inf):
        actual = [distance(tuple(x), tuple(y), p) for x, y in zip(a, b, strict=True)]
        expected = np.linalg.norm(a - b, ord=p, axis=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        gaps.extend(abs(expected - actual))
    cosine = [cosine_distance(tuple(x), tuple(y)) for x, y in zip(a, b, strict=True)]
    np.testing.assert_allclose(
        cosine, [spatial.cosine(x, y) for x, y in zip(a, b, strict=True)], atol=1e-14
    )
    np.testing.assert_allclose([norm(tuple(x)) for x in a], np.linalg.norm(a, axis=1))
    print(f"640 Lp comparisons | max gap={max(gaps):.2e} | 128 cosine checks passed")


def covariance_checks() -> None:
    data = np.array(BASELINE)
    s = np.cov(data, rowvar=False, ddof=1)
    np.testing.assert_allclose(covariance(BASELINE), s)
    metric = Mahalanobis(covariance(BASELINE))
    # SciPy's scalar Mahalanobis function expects inverse covariance.
    inv = np.linalg.inv(s)
    gaps = []
    for point in ARCHIVE.values():
        reference = spatial.mahalanobis(QUERY, point, inv)
        gaps.append(abs(reference - metric(QUERY, point)))
    rng = np.random.default_rng(11)
    for d in (1, 2, 5, 10):
        raw = rng.normal(size=(d, d))
        s = raw @ raw.T + 0.5 * np.eye(d)
        factor = Mahalanobis(tuple(map(tuple, s)))
        for x, y in rng.normal(size=(16, 2, d)):
            whitened = np.linalg.solve(np.linalg.cholesky(s), x - y)
            expected = np.linalg.norm(whitened)
            gaps.append(abs(expected - factor(tuple(x), tuple(y))))
    np.testing.assert_allclose(gaps, 0, atol=1e-12)
    print(f"{len(gaps)} Mahalanobis checks | max gap={max(gaps):.2e}")


def other_checks() -> None:
    rows = sample_sets()
    matrix = np.array([[i in row for i in range(128)] for row in rows], dtype=bool)
    actual = [jaccard_distance(a, b) for a, b in combinations(rows, 2)]
    np.testing.assert_allclose(
        actual, spatial.pdist(matrix, metric="jaccard"), atol=1e-15
    )
    rng = np.random.default_rng(19)
    for _ in range(50):
        p, q = rng.dirichlet(np.ones(7), size=2)
        grid = np.cumsum(rng.uniform(0.1, 5.0, 7))
        reference = wasserstein_distance(grid, grid, u_weights=p, v_weights=q)
        np.testing.assert_allclose(
            wasserstein(tuple(p), tuple(q), tuple(grid)), reference, atol=1e-13
        )
        np.testing.assert_allclose(kl(tuple(p), tuple(q)), entropy(p, q), atol=1e-13)
    print("SciPy agreement | 4950 Jaccard pairs, 50 KL and 50 uneven-grid W1 cases")
    z = (3.0, 0.5)
    sparse, smooth = penalties(z, 1.0)
    design = np.eye(2)
    lasso = Lasso(alpha=0.5, fit_intercept=False).fit(design, z)
    ridge = Ridge(alpha=1.0, fit_intercept=False).fit(design, z)
    np.testing.assert_allclose(sparse, lasso.coef_)
    np.testing.assert_allclose(smooth, ridge.coef_)
    print("Identity design | Lasso and Ridge coefficients agree")


def retrieval() -> None:
    """Ground truth is deliberately directional. Magnitude varies independently."""
    rng = np.random.default_rng(140)
    prototypes = rng.normal(size=(8, 64))
    labels = np.repeat(np.arange(8), 8)
    targets = np.repeat(np.arange(8), 4)
    corpus = prototypes[labels] + rng.normal(0, 1.2, (64, 64))
    queries = prototypes[targets] + rng.normal(0, 1.2, (32, 64))
    corpus *= np.exp(rng.uniform(-2.0, 2.0, (64, 1)))
    ids = [f"R{i:02}" for i in range(len(corpus))]
    raw = {key: tuple(row) for key, row in zip(ids, corpus, strict=True)}
    normalized = {key: unit(x) for key, x in raw.items()}
    unit_corpus = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    unit_queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    scores = unit_queries @ unit_corpus.T
    hits = [0, 0, 0]
    for n, (query, target) in enumerate(zip(queries, targets, strict=True)):
        q = tuple(query)
        for j, (metric, maximize) in enumerate(
            ((distance, False), (dot, True), (cosine_distance, False))
        ):
            best = top_k(q, raw, metric, 1, maximize=maximize)[0][0]
            hits[j] += int(labels[ids.index(best)] == target)
        expected = [ids[j] for j in np.argsort(-scores[n], kind="stable")[:5]]
        for metric, maximize in (
            (distance, False),
            (dot, True),
            (cosine_distance, False),
        ):
            got = top_k(unit(q), normalized, metric, 5, maximize=maximize)
            if [key for key, _ in got] != expected:
                raise AssertionError("Unit-vector top-five order changed.")
    print(
        "Synthetic retrieval | 64 items, 32 separate queries, 64 dimensions, 8 groups"
    )
    print(
        f"Same group at rank one | L2={hits[0]}/32  dot={hits[1]}/32  cosine={hits[2]}/32"
    )
    print(
        "Normalized top-five order | L2, dot, cosine and NumPy agree on 32/32 queries"
    )


if __name__ == "__main__":
    vector_checks()
    covariance_checks()
    other_checks()
    retrieval()
