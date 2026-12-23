# 15 · Statistics for Machine Learning

[Curriculum](../../ROADMAP.md#phase-01) · [Service comparison](main.py) · [Experiments](experiments.py) · [Statistical testing guide](outputs/skill-statistical-testing.md)

## 1. The problem

An inference service has two versions. B finishes 2 ms faster on average in a small replay. Replacing A takes maintenance work, so the example team sets a minimum worthwhile saving of **3 ms** before looking at the results. This threshold is a teaching assumption. The data are synthetic.

Three questions require different evidence.

1. What happened in the recorded runs?
2. How precisely do these runs estimate the mean change on comparable workloads?
3. Does the uncertainty still allow savings below the product target?

An accurate answer to the first question cannot resolve the other two. For example, a move from 87% to 89% accuracy on 100 cases amounts to two more correct predictions. The totals hide whether both versions failed on the same cases. Always retain the pairing when the evaluation design supplies it.

## 2. The concept

A **population** is the set or process of interest. A **sample** contains the units observed. A **parameter** describes the population, such as its mean latency. A **statistic** is computed from a sample to summarize or estimate something, such as the sample mean.

Descriptive statistics report what we saw. Statistical inference connects those observations to a population under assumptions about the sampling process. A sample can be large and systematically unrepresentative.

We use three separate examples.

| Dataset | Unit | Purpose |
| --- | --- | --- |
| Five request times | One request | Describe the center and the slow tail |
| Eight matched workloads | One independently drawn workload run on both versions | Estimate the average paired change |
| Two independent groups and two category counts | One independent observation per unit | Show how the test changes with the design |

For the matched example, each row holds the measured mean latency in milliseconds of one workload on each version. Each workload has equal weight. Define change as **B minus A** throughout. A negative value means B finished sooner.

| Workload | A | B | Change |
| ---: | ---: | ---: | ---: |
| 1 | 100 | 97 | -3 |
| 2 | 120 | 119 | -1 |
| 3 | 90 | 85 | -5 |
| 4 | 110 | 110 | 0 |
| 5 | 105 | 103 | -2 |
| 6 | 95 | 96 | 1 |
| 7 | 115 | 111 | -4 |
| 8 | 85 | 83 | -2 |

The two columns share workload difficulty. Comparing within rows removes a large source of variation. A service handling separate randomized traffic in each arm would require an independent-sample analysis. Counting every request within the same workload as an independent pair can make an interval artificially narrow.

## 3. Under the hood

```mermaid
flowchart TD
    A[Choose metric and independent unit] --> B[Align versions by workload ID]
    B --> C[Check finite paired measurements]
    C --> D[Form eight signed differences]
    D --> E[Mean and standard error]
    E --> F[Paired t test and interval]
    C --> G[Resample whole rows]
    G --> H[Bootstrap interval]
    F --> I[Compare with zero and the product target]
    H --> I
```

Sort a copy to compute percentiles. Sorting A and B separately before subtraction destroys their alignment. In production join on a stable key and reject missing or duplicate keys before constructing the ordered columns. Here the input rows are already aligned and `zip(..., strict=True)` detects different lengths.

In a repeated experiment the observed mean will vary. We need to distinguish the spread **of observations** from the spread **of an estimated mean**. Taking more independent observations reduces the second, even when the first stays the same.

## 4. Mathematics

### Describe individual requests

Use the sorted latencies $(20,22,22,24,112)$ ms. Let $n=5$ be the count, $x_i$ an observation and $\sum$ addition over the indicated observations.

- The sample mean is $\bar x=\sum_i x_i/n=(20+22+22+24+112)/5=200/5=40$ ms.
- The median is the middle value, 22 ms. With an even count, average the two central values.
- The mode is the most frequent value, 22 ms. The implementation returns every tied mode. If nothing repeats it reports an empty tuple.
- The range is $112-20=92$ ms. The slow request moves the mean far above four of the five observations.

For percentile $p$ on a 0 to 100 scale, linearly interpolate at zero-based position $h=(n-1)p/100$. Let $i=\lfloor h\rfloor$ and $f=h-i$. Use $(1-f)x_i+fx_{i+1}$ for fractional positions, reading the sorted array from index zero. At a whole position just take that element.

For P95 the position is $4(0.95)=3.8$. The adjacent values are 24 and 112. The estimate is $0.2(24)+0.8(112)=4.8+89.6=94.4$ ms. P99 gives $24+0.96(112-24)=108.48$ ms. The quartiles are $Q_1=22$ and $Q_3=24$, giving an interquartile range of $24-22=2$ ms. Interpolated estimates can lie between observed values. Five requests give very little evidence about a production tail.

### Variance, standard deviation and the missing degree of freedom

The residuals around 40 are $(-20,-18,-18,-16,72)$. They sum to zero. Squaring retains their magnitudes.

```math
\sum_i(x_i-\bar x)^2 =400+324+324+256+5184=6488.
```

If these are the entire population, the population variance is $\sigma^2=6488/5=1297.6$ square milliseconds. If they are independent draws from the same population with finite variance, estimate that variance with $s^2=6488/(5-1)=1622$. The sample standard deviation is $s=\sqrt{1622}=40.2741$ ms.

Why divide by $n-1$? Once we fit the mean, the last residual is determined by the other $n-1$. More precisely, with true mean $\mu$ expand around $\bar x$. The cross term vanishes because the residuals sum to zero.

```math
\sum_i(x_i-\bar x)^2=\sum_i(x_i-\mu)^2-n(\bar x-\mu)^2.
```

Taking the expectation, meaning the average over repeated samples, gives $n\sigma^2-n(\sigma^2/n)=(n-1)\sigma^2$. Dividing by $n-1$ therefore removes the bias in the variance estimate. Taking a square root restores the measurement unit. The square root itself need not be unbiased.

### Covariance and correlation

For two aligned columns, sample covariance is the sum of products of centered values divided by $n-1$. Positive values indicate a tendency to move together. A change of units changes covariance. Dividing it by both sample standard deviations gives a dimensionless Pearson coefficient $r$.

```math
\begin{aligned}
s_{xy}&=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{n-1},\\
r&=\frac{s_{xy}}{s_xs_y}
=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}
{\sqrt{\sum_i(x_i-\bar x)^2}\sqrt{\sum_i(y_i-\bar y)^2}}.
\end{aligned}
```

The divisors cancel. This is [cosine similarity](../14-norms-and-distances/README.md) of the centered columns. A constant column has zero centered length, making the correlation undefined. Computing the coefficient requires no normality assumption. Particular inference procedures for it have additional assumptions.

Take $x=(1,2,3,4)$ and $y=(1,4,9,16)$. Their means are 2.5 and 7.5. Centering yields $(-1.5,-0.5,0.5,1.5)$ and $(-6.5,-3.5,1.5,8.5)$.

- The products add to $9.75+1.75+0.75+12.75=25$.
- The squared lengths are $2.25+0.25+0.25+2.25=5$ and $42.25+12.25+2.25+72.25=129$.
- Pearson gives $25/\sqrt{5\cdot129}=0.984374$. It measures linear association.
- Spearman computes Pearson after replacing values with ranks. Both ranks are $(1,2,3,4)$, so the result is 1. The increasing relation is perfectly monotonic. A tie occupying ranks 2 and 3 gets rank 2.5 in both positions.

With centered data matrix $X_c$ and one observation per row, the sample covariance matrix is

```math
S=\frac{X_c^\top X_c}{n-1}
=\frac13\begin{bmatrix}5&25\\25&129\end{bmatrix}.
```

The superscript denotes transpose. Diagonal entries are variances and off-diagonal entries are covariances. The matrix is symmetric and positive semidefinite because $v^\top Sv=\lVert X_cv\rVert_2^2/(n-1)\ge0$ for every vector $v$. This connects to PCA and to the covariance used for Mahalanobis distance. Correlation alone cannot establish causation. A shared increase in traffic can raise both queue depth and latency.

### Mean uncertainty and the central limit theorem

For independent, identically distributed observations with finite variance $\sigma^2$, variances add. Dividing a sum by $n$ divides its variance by $n^2$.

```math
\operatorname{Var}(\bar X)=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n},
\qquad
\widehat{SE}(\bar X)=\frac{s}{\sqrt n}.
```

The standard error (SE) estimates how much the mean would vary across repeated samples. Multiplying the sample size by four halves this scale. The central limit theorem says the standardized mean $\sqrt n(\bar X-\mu)/\sigma$ approaches the standard normal distribution for positive, finite variance under these assumptions. Individual observations may remain skewed. There is no universal minimum sample size. Heavy tails, dependence and skewness affect the argument.

### A paired test, step by step

Use the independent workload differences $D_i=B_i-A_i$. For a two-sided test, the null hypothesis $H_0$ sets the population mean change $\mu_D$ to zero. The alternative $H_1$ allows any nonzero change. Choose the significance level $\alpha=0.05$ before examining the test.

1. The differences are $(-3,-1,-5,0,-2,1,-4,-2)$ ms. Their sum is $-16$ ms. The mean is $\bar D=-16/8=-2$ ms.
2. Subtract $-2$ to get residuals $(-1,1,-3,2,0,3,-2,0)$. Their squared sum is $1+1+9+4+0+9+4+0=28$.
3. The sample variance is $28/7=4$ square milliseconds. The sample SD is 2 ms. The SE is $2/\sqrt8=0.707107$ ms.
4. The test statistic is the distance from the null in units of SE. Here $t=(\bar D-0)/SE=-2/0.707107=-2.828427$, with $\nu=n-1=7$ degrees of freedom.
5. Under independent normal differences the null statistic follows Student's t distribution exactly. The two-sided tail probability is $p=P(|T_7|\ge2.828427\mid H_0)=0.0254636$. This counts outcomes at least as extreme in either direction under the null model. It supplies no posterior probability that the null is true.
6. Here $p<0.05$, so the test rejects zero mean change under its assumptions. A failure to reject would leave the difference unresolved. It would take a separate equivalence analysis to establish a negligible difference.

With eight pairs, the shape and independence of the differences matter. The exact t interpretation is conditional on the model. Synthetic rounded values illustrate the calculation. They cannot validate assumptions about live traffic.

For a two-sided 95% confidence interval (CI), leave 2.5% in each tail. The critical value $t_{0.975,7}=2.364624$ bounds the middle 95% of a Student distribution with seven degrees of freedom. Rearrange $|(\bar D-\mu_D)/SE|\le t_{0.975,7}$ to get

```math
\bar D\pm t_{0.975,7}\frac{s_D}{\sqrt n}
=-2\pm2.364624(0.707107)=[-3.672,-0.328]\ \mathrm{ms}.
```

In repeated sampling under this model, 95% of intervals constructed this way cover the fixed population mean. The interval describes uncertainty in the mean, not a range containing 95% of requests.

Both endpoints are below zero. The right endpoint is **above -3 ms**. The example rule requires the entire interval to support a saving of at least 3 ms. This comparison leaves that target unresolved. Paired effect size $d_z=\bar D/s_D=-2/2=-1$ expresses the change in standard deviations of differences. The product threshold stays in milliseconds.

### Different data, different tests

**One sample.** Compare independent readings $(93,95,97,99)$ with a fixed 100 ms reference. The mean is 96. The squared deviations sum to $9+1+1+9=20$. Hence $s^2=20/3$, $SE=\sqrt{(20/3)/4}=1.2910$, and $t=(96-100)/1.2910=-3.0984$ with three degrees of freedom. The interval estimates the population mean itself.

**Two independent groups.** Use Welch's test when different units receive A and B. Let $u=s_A^2/n_A$ and $v=s_B^2/n_B$ be the estimated variance contributions. Independence lets us add their variances, even for a difference. Welch's approximation accounts for estimating them separately.

```math
t=\frac{\bar B-\bar A}{\sqrt{u+v}},
\qquad
\nu=\frac{(u+v)^2}{u^2/(n_A-1)+v^2/(n_B-1)}.
```

Use $(98,100,102)$ for A and the preceding four readings for B. The two means are 100 and 96, with $u=4/3$ and $v=5/3$. Thus $SE=\sqrt3$, $t=-4/\sqrt3=-2.3094$ and $\nu=243/49\approx4.959$. At the 5% level the two-sided test leaves zero unresolved. A descriptive standardized contrast uses pooled SD $\sqrt{(2\cdot4+3\cdot20/3)/5}=\sqrt{28/5}$. Independent Cohen's $d=-4/\sqrt{28/5}=-1.6903$. A large point estimate can be imprecise.

**Category counts.** For a goodness-of-fit test, $O_i$ is the observed count and $E_i$ the count expected under a fixed model. Under a 50/50 reference for 200 independent events, the expected counts are 100 in each category. With observed counts of 120 and 80,

```math
\chi^2=\sum_i\frac{(O_i-E_i)^2}{E_i}
=\frac{20^2}{100}+\frac{(-20)^2}{100}=4+4=8.
```

There are two categories and one fixed total, giving one degree of freedom. The upper-tail probability is about 0.004678. The chi-square approximation needs adequate expected counts. For sparse counts consider a suitable exact test. Estimating category probabilities from the same observations changes the degrees of freedom.

**Rank methods.** Parametric tests specify a distributional model. Rank methods also have assumptions. Mann–Whitney U compares two independent distributions using order. A median-shift interpretation requires further shape assumptions. Wilcoxon signed-rank uses independent paired differences and symmetry for the usual location interpretation. Neither procedure automatically estimates the same mean contrast as a t test. The [testing guide](outputs/skill-statistical-testing.md) includes paired binary outcomes and more than two groups.

### Repeated decisions

A Type I error rejects a true null. A Type II error misses a particular real effect. If the Type II probability is $\beta$, power is $1-\beta$. Specifying the effect and noise level matters for every power calculation.

Under 20 independent true nulls with exact per-test error rate 0.05, the probability of avoiding all false positives is $0.95^{20}$. The probability of at least one false positive is $1-0.95^{20}=0.6415$. One false positive is expected on average. A particular family can have zero, one or more.

Bonferroni uses $0.05/20=0.0025$ for each test, or adjusts each p-value to $\min(1,20p)$. Adding the per-test error bounds gives at most $20(0.0025)=0.05$ for any false positive. This bound also holds with dependent tests. Specify the family in advance.

## 5. Visualization

The first row shows observed workload changes. The next two rows estimate the **mean** change. The shaded region meets the illustrative target. The histogram counts the means of resampled pairs. An individual workload can get slower even when the estimated mean change is favorable.

![Eight changes, both intervals below zero and crossing the target, and the bootstrap distribution.](outputs/paired-bootstrap.png)

The cubic curve is monotonic. The U-shaped example is deterministic even with zero linear and rank correlation. The panels use different vertical scales to display the shapes.

![A line, an increasing cubic and a U-shaped function with their correlations.](outputs/association.png)

For the next figure, each observation comes from an exponential distribution with mean and SD of 40 ms. For each size we generate 3,000 independent samples and keep their means. The formula for their spread predicts $40/\sqrt{1}=40$, $40/\sqrt4=20$ and $40/\sqrt{36}=6.67$ ms. The same bins and scales are used throughout.

![Increasing the sample size concentrates the mean near 40 milliseconds.](outputs/sample-means.png)

## 6. Build from scratch

The core scripts use the Python standard library. The following small example reproduces the paired calculation without a statistics package.

```python
import math

a = (100, 120, 90, 110, 105, 95, 115, 85)
b = (97, 119, 85, 110, 103, 96, 111, 83)
changes = [right - left for left, right in zip(a, b, strict=True)]
n = len(changes)
average = math.fsum(changes) / n
squared_error = math.fsum((x - average) ** 2 for x in changes)
sd = math.sqrt(squared_error / (n - 1))
se = sd / math.sqrt(n)
print(average, sd, se, average / se)
```

### Bootstrap with replacement

Use the observed rows as a small empirical population. Draw eight rows with replacement, so one workload can occur repeatedly while another never appears. Compute the mean change. Repeat 10,000 times and take percentiles 2.5 and 97.5 of the resulting changes.

For example, one possible sequence of one-based row IDs is $(1,1,3,4,5,6,6,8)$. It gives $(-3,-3,-5,0,-2,1,1,-2)$, whose sum is $-13$ and mean is $-1.625$. Another selection can produce a different mean. For a mean difference, resampling aligned differences is equivalent to drawing paired rows. For a nonlinear metric such as the difference of medians, recompute both metrics on the same resampled rows.

With the lab directory on the import path, the reusable implementation accepts a callable that computes a statistic.

```python
from main import PAIRS
from resampling import bootstrap, mean_change

result = bootstrap(PAIRS, mean_change, draws=10000, seed=15)
print(result.estimate, result.interval())
```

The percentile method approximates uncertainty from the empirical distribution. It assumes the resampling units represent the population and preserve the relevant dependence. More draws improve Monte Carlo precision. They cannot create independent workloads or recover a missing tail. With just eight pairs, this interval is a sensitivity check. The t interval and bootstrap share the same evidence.

## 7. Code explanation

| File | Responsibilities |
| --- | --- |
| [descriptive.py](descriptive.py) | Validate finite data, compute summaries, tied ranks, centered cosine and covariance |
| [inference.py](inference.py) | Mean tests, effect sizes, goodness of fit and multiplicity |
| [tails.py](tails.py) | Evaluate tail areas and invert a tail to find a critical value |
| [resampling.py](resampling.py) | Resample independent units, record replicate statistics and extract percentile intervals |
| [experiments.py](experiments.py) | Estimate false positives, power, precision and the spread of sample means |
| [main.py](main.py) | Define the data, comparisons and decision rule |

A frozen Python dataclass groups each result like a Java record. A statistic passed into `bootstrap` plays the role of a Java functional interface. Python accepts a function directly. The generic row type lets a row be one number or a complete pair. A seed local to each `random.Random` instance makes runs repeatable without changing global random state.

The descriptive implementation subtracts a common offset before centering. This protects small differences near large values and ensures repeated decimal readings have exactly zero centered length. Sample variance requires two observations. A zero standard error makes a t statistic undefined. The code rejects nonfinite inputs, ragged matrices, misaligned columns, unmatched totals and nonpositive expected counts.

**Computing the tails.** For a two-sided Student test, set $x=\nu/(\nu+t^2)$. The probability is $I_x(\nu/2,1/2)$, where $I$ denotes the regularized incomplete beta function, the normalized area of a beta density up to $x$. [tails.py](tails.py) evaluates a [continued fraction](https://dlmf.nist.gov/8.17), reflecting the argument when useful. It evaluates small tail probabilities directly to avoid losing them to subtraction near one. The p-value decreases as the magnitude of t grows, so bisection can recover the critical value. More details on cancellation appear in [Numerical Stability](../13-numerical-stability/README.md).

For chi-square tails the degrees of freedom are integers here. The code starts with the upper tail for one degree of freedom using `math.erfc` or for two using an exponential. Each [gamma recurrence](https://dlmf.nist.gov/8.8) adds two degrees. These routines are educational and tested over the ranges in [compare.py](compare.py). Use a validated scientific library for production tails, especially at extreme arguments.

Let $n$ denote independent units, $d$ features and $R$ resamples. Extra memory includes checked copies of the inputs.

| Operation | Time | Extra space |
| --- | --- | --- |
| Mean, sample variance, Pearson, mean contrasts | $O(n)$ before distribution calculations | $O(n)$ |
| Sorted summary or Spearman | $O(n\log n)$ | $O(n)$ |
| Sample covariance | $O(nd^2)$ | $O(nd+d^2)$ |
| Paired bootstrap of the mean and sorted endpoints | $O(Rn+R\log R)$ | $O(n+R)$ |
| Bootstrap of a median by sorting | $O(Rn\log n+R\log R)$ | $O(n+R)$ |

Only the validation script materializes the entire bootstrap index table to compare every replicate. It uses $O(Rn)$ space.

## 8. Execution

Run in Windows PowerShell from the learning project root. The main lab, experiments and unit tests run with site packages disabled. The optional checks and plots use [requirements.txt](requirements.txt).

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\15-statistics-for-ml'
& $python -B -S "$lab\main.py"
& $python -B -S "$lab\experiments.py"
& $python -B -S -m unittest discover -s $lab
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m unittest discover -s $lab -v
```

### Observed service comparison

```text
Individual requests | ms (20.0, 22.0, 22.0, 24.0, 112.0)
Mean=40  median=22  modes=(22.0,)  range=92
Q1=22  Q3=24  IQR=2  P95=94.4  P99=108.48
Population variance=1297.6  sample variance=1622  sample SD=40.2741
Square on positive inputs | Pearson=0.984374  Spearman=1.000000
Sample covariance | rows are observations
   1.6667    8.3333
   8.3333   43.0000

Matched workloads | B minus A in ms
Mean A=102.5  mean B=100.5  changes=(-3.0, -1.0, -5.0, 0.0, -2.0, 1.0, -4.0, -2.0)
Paired | estimate=-2.000  SE=0.7071  t=-2.8284  df=7.000  p=0.0254636
95% t interval [-3.672, -0.328] ms
Paired dz=-1.000
Paired bootstrap | 10000 draws  SE=0.6574  95% interval [-3.250, -0.750] ms
95% t interval supports saving at least 3 ms: False

Separate examples | independent groups and fixed category counts
One sample vs 100 ms | estimate=96.000  SE=1.2910  t=-3.0984  df=3.000  p=0.0533627
95% t interval [91.891, 100.109] ms
Welch B minus A | estimate=-4.000  SE=1.7321  t=-2.3094  df=4.959  p=0.0693883
95% t interval [-8.463, 0.463] ms
Independent pooled d=-1.6903
Goodness of fit | chi2=8  df=1  p=0.004678
20 tests | raw rejections=4  corrected=1
All null and independent | P(at least one false positive)=0.6415  threshold=0.0025
Illustrative median bootstrap | estimate=22  interval=(20.0, 112.0) ms
```

The median bootstrap on five requests spans the observed extremes. The two confidence methods for mean change agree in direction and both leave the saving target uncertain. The one-sample and Welch examples use other observations to illustrate different questions. The 20 p-values are a constructed family for checking the correction.

### Repeated experiments

```text
Independent A/B simulation | 1000 runs per case, SD=10 ms, alpha=0.05
n/arm= 25  Type I=0.055  Type II=0.845  power=0.155
n/arm=100  Type I=0.056  Type II=0.461  power=0.539
n/arm=200  Type I=0.056  Type II=0.137  power=0.863
Fixed summary | change=-0.2 ms, SD=2 ms, dz=-0.1
n=  16  t=-0.4  p=0.694795  95% interval [-1.266, 0.866] ms
n=1600  t=-4.0  p=6.62338e-05  95% interval [-0.298, -0.102] ms
Exponential requests | 3000 sample means per size
n= 1  mean=39.49  SD of means=41.44  theory=40.00 ms
n= 4  mean=40.39  SD of means=20.72  theory=20.00 ms
n=36  mean=40.44  SD of means=6.67  theory=6.67 ms
```

Each group in the A/B study has a standard deviation of 10 ms. At each sample size we simulate 1,000 independent experiments under zero shift and 1,000 with a shift of -3 ms. Within a size, the two scenarios reuse the same noise so that only the shift changes. The rejection rate under zero shift estimates Type I error. The fraction rejected under the specified shift estimates power to detect a difference from zero. These are Monte Carlo estimates with random variation.

The fixed-summary comparison holds the observed mean and sample SD constant as a hypothetical calculation. Moving from 16 to 1,600 reduces the SE from 0.5 to 0.05 ms and changes t from -0.4 to -4. The mean saving remains 0.2 ms. The exercise illustrates precision and does not add measurements to the eight-workload study.

The 57 distinct [descriptive](tests/test_descriptive.py), [inference](tests/test_inference.py) and [resampling](tests/test_resampling.py) tests passed both with and without site packages. [figures.py](figures.py) generated the three illustrations locally.

## 9. Production approach

[compare.py](compare.py) checks the implementation against NumPy and SciPy on CPU.

```text
60 datasets | means, variance, percentiles, covariance, Pearson and Spearman agree
180 t tests and intervals | largest absolute p gap=4.09e-14
99 Student tails and 27 critical values agree
20 goodness-of-fit tests and 160 chi-square tails agree
10000 shared-index bootstrap means match NumPy exactly
Bootstrap SE in ms | lab=0.6574  SciPy=0.6626  empirical theory=0.6614
```

- Use the same percentile convention and sample variance divisor. NumPy uses `ddof=1` for sample variance and `rowvar=False` when observations occupy rows of a covariance input matrix.
- [SciPy paired tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) subtract their second argument from their first. Call `ttest_rel(B, A)` to preserve this lab's sign. For [independent Welch tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html), use `ttest_ind(B, A, equal_var=False)`. Use [goodness of fit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html) only for suitable independent category counts.
- [SciPy bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) accepts `paired=True` and `method="percentile"`. Identical indices produced exact agreement with NumPy for all 10,000 replicates. SciPy uses a separate random stream here. Its estimated SE and ours are close to the conditional bootstrap value $\sqrt{(28/8)/8}=\sqrt{3.5/8}=0.6614$ ms. The empirical distribution has divisor eight, explaining the difference from the sample-based 0.7071 ms.
- Freeze the endpoint, sampling unit, confidence level, testing family, stopping plan and practical threshold before collecting the evaluation set. A p-value alone cannot justify release. See the [ASA statement](https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf), [NIST confidence limits](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/conflimi.htm) and [Bonferroni method](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm).
- Repeated requests from a session, related documents and overlapping training folds are dependent. Use the correct grouping or an appropriate repeated-evaluation method. The [scikit-learn model comparison example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html) discusses the issue for cross-validation.

## 10. Real-world applications

For a Java backend, persist the workload ID, model revision, traffic cohort, units and error status. Verify completeness, randomize execution order to reduce warm-cache effects and keep the comparison direction stable in reporting. Evaluate accuracy, latency tails, cost and error rates against agreed limits. Avoid dropping timeouts silently. A group of repeated requests can be a single independent unit.

For offline ML, hold out final test data, fit preprocessing only on the training split and retain both predictions on each example. On the same binary classification cases, a paired categorical procedure such as McNemar's test can use the disagreements. For imbalanced labels, compare with a majority baseline and report appropriate class metrics. For model selection across many configurations, account for reuse of validation data and confirm the final selection independently.

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/statistics-for-ml) and [pinned repository](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml) supply the scope. The reference [notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml/docs/en.md) describe shared indices for matched predictions. Its [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml/code/statistics.py) and [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml/code/statistics.ts) helpers draw each sample separately for independent comparisons. This lab draws complete matched rows for its main example. It keeps the sign consistent, uses t critical values for unknown spread, and treats the [reference decision checklist](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml/outputs/skill-statistical-testing.md) as a starting point for checking assumptions.

[Previous · Norms and Distances](../14-norms-and-distances/README.md) · [Next · Sampling Methods](../16-sampling-methods/README.md)
