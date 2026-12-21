"""Check both teaching algorithms against independent CPU library routines."""

import numpy as np
from gram import gram_svd
from main import DESIGN, LATENCY, OBSERVED, center
from sklearn.decomposition import PCA
from svd import power_svd
from threadpoolctl import threadpool_limits


def compare(a: np.ndarray) -> None:
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    print(f"Reference shape {a.shape} | singular values {s.round(6)}")
    for name, method in (("power", power_svd), ("gram", gram_svd)):
        fit = method(a.tolist())
        left, scales, right = (np.asarray(piece) for piece in fit.full())
        rebuilt = left @ scales @ right
        np.testing.assert_allclose(fit.values, s, rtol=1e-10)
        np.testing.assert_allclose(left.T @ left, np.eye(a.shape[0]), atol=1e-10)
        np.testing.assert_allclose(right @ right.T, np.eye(a.shape[1]), atol=1e-10)
        np.testing.assert_allclose(rebuilt, a, atol=1e-10)
        np.testing.assert_allclose(fit.pseudoinverse(), np.linalg.pinv(a), atol=1e-10)
        for k in range(len(s) + 1):
            approx = np.asarray(fit.reconstruct(k))
            np.testing.assert_allclose(approx, (u[:, :k] * s[:k]) @ vt[:k], atol=1e-10)
            np.testing.assert_allclose(
                np.linalg.norm(a - approx), np.linalg.norm(s[k:]), atol=1e-10
            )
        print(
            f"{name:>6}: rebuild={np.linalg.norm(a-rebuilt):.2e}  spectrum gap={np.max(np.abs(s-fit.values)):.2e}"
        )
    print(f" NumPy: rebuild={np.linalg.norm(a-(u*s)@vt):.2e}")


def check_solvers() -> None:
    for rows, b in ((DESIGN, OBSERVED), (((1, 1),), (6,)), (((1, 2), (2, 4)), (3, 6))):
        answer = np.linalg.lstsq(rows, b, rcond=1e-12)[0]
        for method in (power_svd, gram_svd):
            np.testing.assert_allclose(method(rows).solve(b), answer, atol=1e-10)
    x = np.asarray(center(LATENCY)[1])
    fit = power_svd(x.tolist())
    pca = PCA(svd_solver="full").fit(LATENCY)
    np.testing.assert_allclose(
        np.square(fit.values) / (len(x) - 1), pca.explained_variance_
    )
    np.testing.assert_allclose(
        np.abs(np.asarray(fit.right) @ pca.components_.T), np.eye(2), atol=1e-10
    )
    print("Three least-squares systems and centered PCA agree.")


def inspect_conditioning() -> None:
    # The small difference survives in A but can disappear in its Gram matrix.
    x = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-8]])
    smallest = np.linalg.svd(x, compute_uv=False)[-1]
    gram_value = np.linalg.eigvalsh(x.T @ x)[0]
    print(
        f"Weak direction: direct sigma={smallest:.3e}  smallest Gram eigenvalue={gram_value:.3e}"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        # Match the course's 6 by 4 input without modifying global random state.
        sample = np.random.RandomState(42).standard_normal((6, 4))
        compare(sample)
        compare(sample.T)
        check_solvers()
        inspect_conditioning()
