"""Independent library checks on the CPU, with a separate random stream."""

import math
import random

import numpy as np
from descriptive import covariance_matrix, mean, pearson, percentile, spearman, variance
from inference import chi_squared, one_sample, paired, welch
from main import PAIRS, A, B
from resampling import bootstrap, mean_change
from scipy import stats
from tails import chi_tail, t_critical, t_probability


def compare_samples() -> None:
    rng = np.random.default_rng(68)
    gaps = []
    for index in range(60):
        n = 5 + index
        x = rng.normal(100, 8, size=n).round(0)
        y = x + rng.normal(-2, 3, size=n).round(0)
        z = rng.normal(102, 11, size=n + 3)
        np.testing.assert_allclose([mean(x), variance(x)], [x.mean(), x.var(ddof=1)])
        np.testing.assert_allclose(
            [percentile(x, p) for p in (0, 25, 50, 75, 95, 99, 100)],
            np.percentile(x, [0, 25, 50, 75, 95, 99, 100], method="linear"),
        )
        np.testing.assert_allclose(
            covariance_matrix(zip(x, y, strict=True)), np.cov(x, y)
        )
        np.testing.assert_allclose(
            pearson(x, y), stats.pearsonr(x, y).statistic, atol=1e-13
        )
        np.testing.assert_allclose(
            spearman(x, y), stats.spearmanr(x, y).statistic, atol=1e-13
        )
        for actual, expected in (
            (one_sample(x, 100), stats.ttest_1samp(x, 100)),
            (paired(x, y), stats.ttest_rel(y, x)),
            (welch(x, z), stats.ttest_ind(z, x, equal_var=False)),
        ):
            np.testing.assert_allclose(
                [actual.statistic, actual.df, actual.p],
                [expected.statistic, expected.df, expected.pvalue],
                rtol=1e-10,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                actual.interval(), expected.confidence_interval(), rtol=1e-9, atol=1e-9
            )
            gaps.append(abs(actual.p - expected.pvalue))
    print(
        "60 datasets | means, variance, percentiles, covariance, Pearson and Spearman agree"
    )
    print(f"{len(gaps)} t tests and intervals | largest absolute p gap={max(gaps):.2e}")


def compare_tails() -> None:
    count = 0
    for df in (1, 2, 3, 4.959, 7, 20, 60, 100, 1599):
        for t in (0, 0.001, 0.25, 1, 1.4, 1.8, 2, 3, 6, 12, 20):
            np.testing.assert_allclose(
                t_probability(t, df), 2 * stats.t.sf(t, df), rtol=1e-10, atol=0.0
            )
            count += 1
        for level in (0.9, 0.95, 0.99):
            np.testing.assert_allclose(
                t_critical(df, level), stats.t.ppf((1 + level) / 2, df), rtol=1e-9
            )
    print(f"{count} Student tails and 27 critical values agree")
    for df in range(1, 21):
        counts = [i + 10 for i in range(df + 1)]
        actual = chi_squared(counts, [mean(counts)] * len(counts))
        ref = stats.chisquare(counts)
        np.testing.assert_allclose(
            [actual.statistic, actual.p], [ref.statistic, ref.pvalue], rtol=1e-11
        )
        for statistic in (0, 0.01, 1, 4, 8, 16, 50, 200):
            np.testing.assert_allclose(
                chi_tail(statistic, df),
                stats.chi2.sf(statistic, df),
                rtol=1e-11,
                atol=0.0,
            )
    print("20 goodness-of-fit tests and 160 chi-square tails agree")


def compare_resampling() -> None:
    # Recreate the exact same index table independently for a row-by-row check.
    rng = random.Random(15)
    indices = np.array([[rng.randrange(len(A)) for _ in A] for _ in range(10000)])
    differences = np.asarray(B) - np.asarray(A)
    reference = differences[indices].mean(axis=1)
    result = bootstrap(PAIRS, mean_change)
    np.testing.assert_array_equal(result.replicates, reference)
    np.testing.assert_allclose(result.interval(), np.percentile(reference, [2.5, 97.5]))
    # The variance of one uniform draw from these differences uses divisor n.
    empirical_se = math.sqrt(variance(differences, sample=False) / len(A))
    scipy_boot = stats.bootstrap(
        (np.asarray(A), np.asarray(B)),
        lambda x, y: np.mean(y - x),
        paired=True,
        vectorized=False,
        method="percentile",
        n_resamples=10000,
        rng=np.random.default_rng(27),
    )
    np.testing.assert_allclose(
        [result.se, scipy_boot.standard_error], empirical_se, atol=0.025, rtol=0.0
    )
    print("10000 shared-index bootstrap means match NumPy exactly")
    print(
        f"Bootstrap SE in ms | lab={result.se:.4f}  SciPy={scipy_boot.standard_error:.4f}  empirical theory={empirical_se:.4f}"
    )


if __name__ == "__main__":
    compare_samples()
    compare_tails()
    compare_resampling()
