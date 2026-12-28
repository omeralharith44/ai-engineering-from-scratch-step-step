"""Compare methods on identical rows, targets, transforms and penalty units."""

import numpy as np
from experiments import curve_data, fit_curve, requests, tiny
from regression import Standardizer, evaluate, fit, fit_line, powers
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def numpy_descent(
    X: np.ndarray, y: np.ndarray, rate: float, epochs: int, l2: float
) -> np.ndarray:
    """Vectorized full-batch updates. The last column represents the intercept."""
    design = np.column_stack((X, np.ones(len(y))))
    beta = np.zeros(design.shape[1])
    for _ in range(epochs):
        errors = design @ beta - y
        gradient = 2 * design.T @ errors / len(y)
        gradient[:-1] += 2 * l2 * beta[:-1]
        beta -= rate * gradient
    return beta


def hand_check() -> None:
    X, y = tiny()
    xs = np.asarray(X)
    A = np.column_stack((xs, np.ones(len(X))))
    normal = np.linalg.solve(A.T @ A, A.T @ y)
    direct = fit_line([row[0] for row in X], y)
    np.testing.assert_allclose(normal, [*direct.weights, direct.bias], atol=1e-12)
    for t in (0, 1, 2, 5, 12, 100):
        py = fit(X, y, rate=0.15, epochs=t)
        np.testing.assert_allclose(
            numpy_descent(xs, np.asarray(y), 0.15, t, 0),
            [*py.weights, py.bias],
            atol=1e-13,
            rtol=0,
        )
    print("Normal equations and six training snapshots matched.")


def service_check() -> None:
    X, y = requests(140, 71)
    queries, targets = requests(30, 72)
    local = Standardizer.fit(X)
    library = StandardScaler().fit(X)
    z = library.transform(X)
    zv = library.transform(queries)
    np.testing.assert_allclose(local.transform(X), z, atol=1e-13, rtol=0)
    A = np.column_stack((z, np.ones(len(y))))
    V = np.column_stack((zv, np.ones(len(targets))))
    for l2 in (0.0, 0.1):
        model = fit(local.transform(X), y, rate=0.15, epochs=150, l2=l2)
        raw = local.raw_model(model)
        expected = np.asarray(raw.predict(queries))
        beta = numpy_descent(z, np.asarray(y), 0.15, 150, l2)
        # Multiply the mean-loss objective by n to match the library's sum.
        alpha = len(y) * l2
        reg = np.diag([1.0, 1.0, 0.0])
        augmented = np.vstack((A, np.sqrt(alpha) * reg))
        direct = np.linalg.lstsq(augmented, np.r_[y, 0, 0, 0], rcond=None)[0]
        estimator = Ridge(alpha=alpha) if l2 else LinearRegression()
        sklearn = estimator.fit(z, y).predict(zv)
        largest = 0.0
        for pred in (V @ beta, V @ direct, sklearn):
            np.testing.assert_allclose(pred, expected, atol=1e-10, rtol=0)
            largest = max(largest, np.max(np.abs(pred - expected)))
        print(f"Lambda {l2} | alpha {alpha} | max validation gap {largest:.3e} ms")
        if not l2:
            result = evaluate(targets, expected.tolist())
            np.testing.assert_allclose(
                [result.mae, result.mse, result.r2],
                [
                    mean_absolute_error(targets, sklearn),
                    mean_squared_error(targets, sklearn),
                    r2_score(targets, sklearn),
                ],
                atol=1e-11,
                rtol=0,
            )


def curve_check() -> None:
    xs, y, xv, _ = curve_data()
    grid = np.linspace(-1, 1, 201)
    signal = 12 + 4 * grid + 5 * grid**2
    rng = np.random.default_rng(52)
    noisy = np.asarray(xs)
    truth = 12 + 4 * noisy + 5 * noisy**2
    # Each column is one training realization. Use the same noise for all degrees.
    trials = truth[:, None] + rng.normal(0, 0.8, (len(xs), 100))
    for degree in (1, 2, 5):
        model = fit_curve(xs, y, degree)
        poly = PolynomialFeatures(degree, include_bias=False)
        train = poly.fit_transform(noisy[:, None])
        val = poly.transform(np.asarray(xv)[:, None])
        library = LinearRegression().fit(train, y)
        predictions = model.predict(powers(xv, degree))
        delta = np.max(np.abs(predictions - library.predict(val)))
        np.testing.assert_allclose(predictions, library.predict(val), rtol=0, atol=1e-7)
        design = np.vander(noisy, degree + 1, increasing=True)
        fits = np.linalg.lstsq(design, trials, rcond=None)[0]
        curves = np.vander(grid, degree + 1, increasing=True) @ fits
        rmse = np.sqrt(np.mean((curves - signal[:, None]) ** 2))
        print(
            f"Degree {degree} | max gap {delta:.3e} ms | 100-fit signal RMSE {rmse:.4f} ms"
        )


if __name__ == "__main__":
    hand_check()
    service_check()
    curve_check()
