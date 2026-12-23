"""Compare two inference services on eight matched workloads, measured in ms."""

from descriptive import (
    covariance_matrix,
    describe,
    mean,
    median,
    pearson,
    spearman,
    variance,
)
from inference import (
    MeanTest,
    bonferroni,
    chi_squared,
    cohens_d,
    differences,
    one_sample,
    paired,
    paired_dz,
    welch,
)
from resampling import bootstrap, mean_change

REQUESTS = (20.0, 22.0, 22.0, 24.0, 112.0)
A = (100.0, 120.0, 90.0, 110.0, 105.0, 95.0, 115.0, 85.0)
B = (97.0, 119.0, 85.0, 110.0, 103.0, 96.0, 111.0, 83.0)
PAIRS = tuple(zip(A, B, strict=True))
# Negative changes are faster. A saving of 3 ms is the example product target.
TARGET = -3.0
CONTROL = (98.0, 100.0, 102.0)
CANDIDATE = (93.0, 95.0, 97.0, 99.0)


def overview() -> None:
    sample = describe(REQUESTS)
    print("Individual requests | ms", REQUESTS)
    print(
        f"Mean={sample.mean:g}  median={sample.median:g}  modes={sample.modes}  range={sample.span:g}"
    )
    print(
        f"Q1={sample.q1:g}  Q3={sample.q3:g}  IQR={sample.iqr:g}  P95={sample.p95:.1f}  P99={sample.p99:.2f}"
    )
    print(
        f"Population variance={variance(REQUESTS,sample=False):g}  sample variance={variance(REQUESTS):g}  sample SD={sample.sample_sd:.4f}"
    )
    x = (1.0, 2.0, 3.0, 4.0)
    y = tuple(v * v for v in x)
    print(
        f"Square on positive inputs | Pearson={pearson(x,y):.6f}  Spearman={spearman(x,y):.6f}"
    )
    print("Sample covariance | rows are observations")
    for row in covariance_matrix(zip(x, y, strict=True)):
        print(" ".join(f"{v:9.4f}" for v in row))


def report(label: str, result: MeanTest) -> None:
    low, high = result.interval()
    print(
        f"{label} | estimate={result.estimate:.3f}  SE={result.se:.4f}  t={result.statistic:.4f}  df={result.df:.3f}  p={result.p:.6g}"
    )
    print(f"95% t interval [{low:.3f}, {high:.3f}] ms")


def matched() -> None:
    print("Matched workloads | B minus A in ms")
    print(f"Mean A={mean(A):g}  mean B={mean(B):g}  changes={differences(A,B)}")
    result = paired(A, B)
    report("Paired", result)
    print(f"Paired dz={paired_dz(A,B):.3f}")
    boot = bootstrap(PAIRS, mean_change)
    low, high = boot.interval()
    print(
        f"Paired bootstrap | {len(boot.replicates)} draws  SE={boot.se:.4f}  95% interval [{low:.3f}, {high:.3f}] ms"
    )
    print(
        f"95% t interval supports saving at least {-TARGET:g} ms: {result.interval()[1]<=TARGET}"
    )


def other_designs() -> None:
    print("Separate examples | independent groups and fixed category counts")
    report("One sample vs 100 ms", one_sample(CANDIDATE, 100))
    report("Welch B minus A", welch(CONTROL, CANDIDATE))
    print(f"Independent pooled d={cohens_d(CONTROL,CANDIDATE):.4f}")
    fit = chi_squared((120, 80), (100, 100))
    print(f"Goodness of fit | chi2={fit.statistic:g}  df={fit.df}  p={fit.p:.6f}")
    probabilities = (0.001, 0.012, 0.023, 0.04) + (0.5,) * 16
    adjusted = bonferroni(probabilities)
    print(
        f"20 tests | raw rejections={sum(p<.05 for p in probabilities)}  corrected={sum(p<.05 for p in adjusted)}"
    )
    print(
        f"All null and independent | P(at least one false positive)={1-.95**20:.4f}  threshold={.05/20:.4f}"
    )
    sample = bootstrap(REQUESTS, median, draws=5000)
    print(
        f"Illustrative median bootstrap | estimate={sample.estimate:g}  interval={sample.interval()} ms"
    )


if __name__ == "__main__":
    overview()
    print()
    matched()
    print()
    other_designs()
