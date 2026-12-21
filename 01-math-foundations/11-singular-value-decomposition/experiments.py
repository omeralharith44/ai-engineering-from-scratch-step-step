"""Small, reproducible SVD studies. Only the image uses local public data."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RANKS = (1, 5, 10, 25, 50, 100)
LEVELS = (0.1, 0.5, 1.0, 2.0)
TOPICS = ("Caching", "Storage", "Scheduling")


def approximation(x: np.ndarray, k: int) -> np.ndarray:
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if type(k) is not int or not 1 <= k <= len(s):
        raise ValueError("Rank outside the matrix dimensions.")
    return (u[:, :k] * s[:k]) @ vt[:k]


def digit_sheet() -> np.ndarray:
    """Treat 48 public digit scans as one grayscale array with no padding."""
    archive = ROOT.parent / "10-dimensionality-reduction" / ".cache" / "mnist.npz"
    if not archive.exists():
        raise FileNotFoundError("Run the verified Lesson 10 dataset loader first.")
    with np.load(archive, allow_pickle=False) as data:
        tiles = data["x_train"][:48]
    if tiles.shape != (48, 28, 28) or tiles.dtype != np.uint8:
        raise ValueError("Unexpected digit format.")
    return tiles.reshape(6, 8, 28, 28).transpose(0, 2, 1, 3).reshape(168, 224)


def compression() -> None:
    raw = digit_sheet()
    m, n = raw.shape
    a = raw.astype(float)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    energy = np.cumsum(s * s) / np.sum(s * s)
    k95 = int(np.searchsorted(energy, 0.95)) + 1
    print(f"Image | {m} by {n} | {m*n} pixels | k95={k95}")
    print("  k   entries   count ratio  float32/uint8   energy  relative error")
    for k in RANKS:
        restored = (u[:, :k] * s[:k]) @ vt[:k]
        relative = np.linalg.norm(a - restored) / np.linalg.norm(a)
        entries = k * (m + n + 1)
        parts = [part.astype(np.float32) for part in (u[:, :k], s[:k], vt[:k])]
        stored_bytes = sum(part.nbytes for part in parts)
        if stored_bytes != 4 * entries:
            raise AssertionError("Unexpected factor storage size.")
        single_error = np.linalg.norm(
            a - (parts[0] * parts[1]) @ parts[2]
        ) / np.linalg.norm(a)
        np.testing.assert_allclose(single_error, relative, atol=1e-6)
        np.testing.assert_allclose(relative**2, 1 - energy[k - 1], atol=1e-12)
        print(
            f"{k:3d}  {entries:8d}   {entries/a.size:10.2%}   {stored_bytes/raw.nbytes:11.2%}   {energy[k-1]:6.2%}   {relative:9.2%}"
        )
    print(
        f"Max strictly smaller rank: same precision={(m*n-1)//(m+n+1)}, float32 vs uint8={(m*n-1)//(4*(m+n+1))}"
    )
    np.savez_compressed(CACHE / "image.npz", raw=raw, u=u, s=s, vt=vt)


def fill_missing(observed: np.ndarray) -> np.ndarray:
    """Use known scores only. Fall back to the global observed mean for empty rows."""
    if observed.ndim != 2 or np.isinf(observed).any() or np.isnan(observed).all():
        raise ValueError("Expected a matrix with at least one observed rating.")
    known = ~np.isnan(observed)
    means = np.full(len(observed), np.nanmean(observed), dtype=float)
    np.divide(
        np.nansum(observed, axis=1),
        known.sum(axis=1),
        out=means,
        where=known.any(axis=1),
    )
    return np.where(known, observed, means[:, None])


def ratings() -> None:
    rng = np.random.default_rng(42)
    # Two preference signals and a shared level produce an approximately rank-3 table.
    taste = rng.uniform(-1, 1, (10, 2))
    features = np.array(
        [
            [1, 0],
            [0.9, 0.1],
            [0.8, -0.2],
            [0.7, 0.25],
            [0, 1],
            [0.1, 1],
            [-0.25, 0.8],
            [0.15, 0.8],
        ]
    )
    truth = np.round(np.clip(3 + 1.8 * taste @ features.T, 1, 5), 1)
    hidden = np.zeros_like(truth, dtype=bool)
    for row in hidden:
        row[rng.choice(len(row), size=2, replace=False)] = True
    observed = np.where(hidden, np.nan, truth)
    filled = fill_missing(observed)
    predicted = approximation(filled, 3)
    baseline = np.abs(filled[hidden] - truth[hidden]).mean()
    mae = np.abs(predicted[hidden] - truth[hidden]).mean()
    drift = np.max(np.abs(predicted[~hidden] - truth[~hidden]))
    outside = np.count_nonzero((predicted[hidden] < 1) | (predicted[hidden] > 5))
    print(f"\nRatings | 10 by 8 | {hidden.sum()} hidden | rank 3")
    print(f"Hidden MAE: row means={baseline:.4f}  SVD={mae:.4f}")
    print(f"Outside [1, 5]={outside}  maximum observed change={drift:.4f}")
    for i, j in np.argwhere(hidden)[:3]:
        print(
            f"Row {i}, item {j}: estimate={predicted[i,j]:.3f}  hidden={truth[i,j]:.1f}"
        )
    np.savez_compressed(
        CACHE / "ratings.npz", truth=truth, observed=observed, predicted=predicted
    )


def documents() -> None:
    rng = np.random.default_rng(42)
    labels = np.arange(100) % 3
    vocabulary = (
        "cache",
        "hit",
        "miss",
        "ttl",
        "evict",
        "disk",
        "file",
        "read",
        "write",
        "block",
        "queue",
        "worker",
        "job",
        "retry",
        "delay",
    )
    counts = rng.poisson(0.15, (100, 50))
    for i, topic in enumerate(labels):
        counts[i, topic * 5 : topic * 5 + 5] += rng.integers(2, 7, 5)
    u, s, vt = np.linalg.svd(counts, full_matrices=False)
    scores = u[:, :3] * s[:3]
    np.testing.assert_allclose(scores, counts @ vt[:3].T, atol=1e-10)
    normalized = scores / np.linalg.norm(scores, axis=1, keepdims=True)
    similarities = normalized @ normalized.T
    np.fill_diagonal(similarities, -np.inf)
    same = labels[similarities.argmax(axis=1)] == labels
    print("\nLSA | 100 documents by 50 terms")
    print("First four singular values:", s[:4].round(3))
    print(f"Same topic for closest other document: {same.sum()}/100")
    # Project two query terms using the fitted vocabulary without access to labels.
    query = vt[:3, [vocabulary.index("queue"), vocabulary.index("worker")]].sum(axis=1)
    best = int(np.argmax(normalized @ query / np.linalg.norm(query)))
    print(f"Query 'queue worker': closest row={best}  topic={TOPICS[labels[best]]}")
    np.savez_compressed(CACHE / "topics.npz", scores=scores, labels=labels, values=s)


def denoising() -> None:
    rng = np.random.default_rng(42)
    u = np.linalg.qr(rng.normal(size=(50, 3)))[0]
    v = np.linalg.qr(rng.normal(size=(40, 3)))[0]
    clean = (u * np.array([60, 22, 6])) @ v.T
    # Keep the same pattern while changing only the standard deviation.
    perturbation = rng.standard_normal(clean.shape)
    curves = []
    print("\nNoise study | 50 by 40 | clean rank 3 | k from 1 through 40")
    print("Noise    best k    error vs clean    noisy error")
    for level in LEVELS:
        noisy = clean + level * perturbation
        left, s, right = np.linalg.svd(noisy, full_matrices=False)
        estimate = np.zeros_like(clean)
        errors = []
        for i, value in enumerate(s):
            estimate += value * np.outer(left[:, i], right[i])
            errors.append(np.linalg.norm(estimate - clean) / np.linalg.norm(clean))
        np.testing.assert_allclose(estimate, noisy, atol=1e-11)
        best = int(np.argmin(errors))
        curves.append(errors)
        print(
            f"{level:5.1f}     {best+1:3d}        {errors[best]:10.4f}     {errors[-1]:10.4f}"
        )
    np.save(CACHE / "noise.npy", np.array(curves))


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        compression()
        ratings()
        documents()
        denoising()
