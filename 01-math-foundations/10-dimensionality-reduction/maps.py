"""Explore the same 5,000 digits with linear and nonlinear maps on CPU."""

import os
from collections.abc import Iterator
from pathlib import Path

from dataset import CACHE, mnist

# Keep JIT caches local and use a reproducible single worker in this process.
os.environ["NUMBA_CACHE_DIR"] = str(CACHE / "jit")
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE

MAPS = CACHE / "maps.npz"


def nearest(x: np.ndarray, k: int = 10) -> np.ndarray:
    """Return the k closest distinct row indices per sample. Limit memory by blocks."""
    if x.ndim != 2 or not 0 < k < len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite rows and fewer neighbors than samples.")
    blocks = []
    for start in range(0, len(x), 256):
        block = x[start : start + 256]
        distances = cdist(block, x, "sqeuclidean")
        idx = np.arange(len(block))
        distances[idx, start + idx] = np.inf
        blocks.append(np.argsort(distances, axis=1, kind="stable")[:, :k].copy())
    return np.vstack(blocks)


def recall(original: np.ndarray, current: np.ndarray) -> float:
    if original.shape != current.shape or original.size == 0:
        raise ValueError("Need matching nonempty neighbor sets.")
    matches = original[:, :, None] == current[:, None, :]
    return float(matches.any(axis=2).mean())


def linear_projection(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0)
    cov = centered.T @ centered / (len(x) - 1)
    _, vectors = np.linalg.eigh(cov)
    axes = vectors[:, ::-1][:, :50].copy()
    # One sign per axis, fixed using its largest loading.
    axes *= np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(50)])
    return centered @ axes


def run(output: Path = MAPS) -> None:
    x, labels = mnist()
    projected = linear_projection(x)
    baseline = nearest(x)
    print("MNIST | 5000 rows | recall@10 against 784 pixels", flush=True)
    records = {"labels": labels, "original": baseline}

    def record(name: str, coords: np.ndarray) -> None:
        neighbors = nearest(coords)
        score = recall(baseline, neighbors)
        agreement = (labels[neighbors] == labels[:, None]).mean()
        print(f"{name:12}  recall={score:.4f}  same digit={agreement:.4f}", flush=True)
        records[name] = coords
        records[name + "_recall"] = score
        records[name + "_agreement"] = agreement
        np.savez_compressed(output, **records)

    record("PCA50", projected)
    record("PCA2", projected[:, :2])
    for perplexity in (5, 30, 100):
        model = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=42,
            init="pca",
            max_iter=1000,
            method="barnes_hut",
            n_jobs=1,
        )
        record(f"tsne{perplexity}", model.fit_transform(projected))

    for name, coords in umap_layouts(projected):
        record(name, coords)


def umap_layouts(projected: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    from umap import UMAP

    for neighbors, distance in ((15, 0.1), (15, 0.8), (50, 0.1)):
        model = UMAP(
            n_components=2,
            n_neighbors=neighbors,
            min_dist=distance,
            random_state=42,
            n_jobs=1,
            compatibility_layout=True,
        )
        yield f"umap{neighbors}_{round(10*distance)}", model.fit_transform(projected)


if __name__ == "__main__":
    run()
