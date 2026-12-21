# 07 · Bayes' Theorem & Statistical Thinking

[Phase 01](../../ROADMAP.md#phase-01) · [Run the examples](main.py) · [Inference](inference.py) · [Ticket classifier](classifier.py) · [Library checks](compare.py) · [Reasoning guide](outputs/prompt-bayesian-reasoning.md)

## 1. The problem

A trace contains a slow request. The cache field is missing. A dashboard says that half of all cache misses were slow. An engineer uses 50% as the probability that this request missed the cache. The denominator has changed.

Here is the synthetic log from [Lesson 06](../06-probability-and-distributions/README.md). Every record has equal weight.

| Actual lookup | Fast | Slow | Total |
|---|---:|---:|---:|
| Hit | 76 | 4 | 80 |
| Miss | 10 | 10 | 20 |
| Total | 86 | 14 | 100 |

Among the 20 misses, 10 were slow. Among the 14 slow requests, 10 were misses. The same ten records give **50% in one direction and 71.43% in the other**. The second number answers the tracing question.

## 2. The concept

A **hypothesis** H is one possible explanation or state. Here H means a cache miss. Its complement ¬H means a hit. These possibilities are mutually exclusive and cover all requests. An **observation** E is the evidence available to us, here a slow request.

| Quantity | Meaning for this trace | Value |
|---|---|---:|
| Prior P(H) | Probability of a miss before seeing the speed | 20/100 |
| Likelihood P(E given H) | Probability of slowness among misses | 10/20 |
| Alternative likelihood P(E given ¬H) | Probability of slowness among hits | 4/80 |
| Evidence P(E) | Probability of a slow request across both groups | 14/100 |
| Posterior P(H given E) | Probability of a miss among slow requests | 10/14 |

For a fixed observation, likelihood lets us compare explanations. The likelihoods of the two explanations need not sum to one. Their posterior probabilities do sum to one. Within the log the fractions are exact. Applying them to a future trace assumes comparable traffic and measurement.

## 3. Under the hood

### Route probability through both branches

```text
                       100 requests
                   /                  \
              20 misses               80 hits
              /       \              /       \
         10 slow    10 fast       4 slow    76 fast
            |                        |
            +----- 14 slow total ----+
```

Multiplying a branch weight by the fraction that continues along it gives a joint probability. Keep the slow part of each branch. Divide each surviving weight by the total surviving weight. The relative weights 10 and 4 become 10/14 and 4/14.

A slow observation is ten times as likely after a miss as after a hit, since 0.50/0.05 = 10. This likelihood ratio stays fixed as the traffic mix changes. With only 1% misses, 2,000 requests would contain 20 misses and 1,980 hits. The model then expects 10 slow misses and 99 slow hits. Among slow requests the miss probability falls to 10/109 = 9.17%. Ignoring the starting frequency is called **base rate neglect**.

### Two alarms for a rare fault

In a different synthetic service, one job in 10,000 has a fault. An alarm triggers in 99% of faulty jobs and 1% of healthy jobs. Out of a million jobs, expect 100 faults producing 99 true alarms and 999,900 healthy jobs producing 9,999 false alarms. Only 99/10,098 ≈ 0.98% of alarms indicate a fault.

A second sensor with the same rates gives a posterior of 49.5% after two alarms **if the alarms are independent conditional on the fault state and conditional on its absence**. With the same hypothesis, the first posterior becomes the second prior. Without independence use P(E₂ given H, E₁) and P(E₂ given ¬H, E₁). A duplicate log entry is certain given the first entry under either state. Its likelihoods are 1 and 1, so it leaves the posterior unchanged.

## 4. Mathematics

### Derive the update

The two definitions of conditional probability share the same intersection, written ∩. Multiplying each definition by its denominator gives

```math
P(H\cap E)=P(H\mid E)P(E)=P(E\mid H)P(H).
```

Divide by P(E) when it is positive. Splitting the observations into the disjoint paths H and ¬H gives the law of total probability in the denominator.

```math
P(H\mid E)=
\frac{P(E\mid H)P(H)}
     {P(E\mid H)P(H)+P(E\mid\neg H)P(\neg H)}
=\frac{0.50(0.20)}{0.50(0.20)+0.05(0.80)}
=\frac{0.10}{0.14}=\frac{5}{7}.
```

For a fast trace the likelihoods are 1 − 0.50 = 0.50 and 1 − 0.05 = 0.95. The result becomes 0.10/(0.10 + 0.76) = 10/86 ≈ 11.63%. Weighting the two posterior probabilities by their observation frequencies recovers the original prior, 0.14 × 10/14 + 0.86 × 10/86 = 0.20.

### Estimate a rate from observations

The unknown now is a number θ between 0 and 1, the chance that a request succeeds. Suppose requests are independent given a common θ. Write s for the success count, f for the failure count, and D for the observations. For a particular ordered sequence, the likelihood is

```math
L(\theta)=P(D\mid\theta)=\theta^s(1-\theta)^f.
```

When only counts are recorded, a binomial coefficient counts the possible orders. That factor is constant in θ, so it does not change the maximizing value. The **maximum likelihood estimate** (MLE) picks the value that makes the data most likely. Natural log is increasing, so the maximizing point is unchanged by taking logs. Use the chain rule from Lesson 05.

```math
\begin{aligned}
\ell(\theta)&=s\ln\theta+f\ln(1-\theta)\\
\ell'(\theta)&=\frac{s}{\theta}-\frac{f}{1-\theta}=0\\
s(1-\theta)&=f\theta\\
s&=(s+f)\theta\\
\widehat\theta_{\rm MLE}&=\frac{s}{s+f}=\frac{7}{10}=0.7.
\end{aligned}
```

With both counts positive the second derivative is −s/θ² − f/(1−θ)² < 0, confirming a maximum. All failures give a boundary estimate of zero and all successes give one. With no trials the data alone do not choose a unique estimate.

### A distribution over the unknown rate

The Beta family describes uncertainty over θ. Its two positive shape parameters α and β control how much density lies near different rates. The symbol ∝ means proportional to, omitting a factor independent of θ. The prior density integrates to one after normalization.

```math
p(\theta)\propto\theta^{\alpha-1}(1-\theta)^{\beta-1}.
```

Beta(1, 1) is uniform because both powers are zero. Beta(2, 2) favors central values. Multiplying the prior by the likelihood adds exponents.

```math
\begin{aligned}
p(\theta\mid D)&\propto
\theta^{\alpha-1}(1-\theta)^{\beta-1}
\theta^s(1-\theta)^f\\
&=\theta^{(\alpha+s)-1}(1-\theta)^{(\beta+f)-1}.
\end{aligned}
```

The posterior is Beta(α + s, β + f). This is **conjugacy**. A Beta prior with Bernoulli observations or a binomial count yields another Beta distribution. For a continuous parameter the normalizer is an integral over all possible parameter values.

Let a = α + s and b = β + f. The **maximum a posteriori** estimate (MAP) is the mode, the peak of the posterior density. For a > 1 and b > 1 the same derivative calculation as MLE, with counts a − 1 and b − 1, gives (a − 1)/(a + b − 2). The posterior mean instead averages possible rates weighted by their density. Integrating θ times the normalized Beta density gives a/(a+b). This also predicts the next success probability under this model.

| Estimate after 7 successes and 3 failures | Calculation | Result |
|---|---|---:|
| MLE | 7/10 | 0.700000 |
| MAP with Beta(2, 2) | Beta(9, 5) has mode (9 − 1)/(9 + 5 − 2) | 0.666667 |
| Posterior mean with Beta(2, 2) | 9/(9 + 5) | 0.642857 |
| MAP with Beta(10, 10) | Beta(17, 13) has mode 16/28 | 0.571429 |

The posterior standard deviation is √[ab/((a+b)²(a+b+1))]. Holding the mean fixed and increasing a+b concentrates the distribution. A stronger prior can be harmful if it misrepresents the population. The interior mode formula does not apply to flat or boundary cases. The code handles one-sided modes and reports a missing unique mode explicitly.

### Why a prior can act as regularization

For weights w with independent zero-centered Gaussian priors of variance τ², their joint prior density is proportional to exp(−Σᵢ wᵢ²/(2τ²)). Taking the negative logarithm of likelihood times prior gives the following objective up to a constant.

```math
-\ln P(D\mid w)+\frac{1}{2\tau^2}\sum_i w_i^2
```

The second term is an L2 penalty. Smaller τ means a stronger penalty. If the data loss is averaged over n records, divide the penalty by n as well to preserve the same optimum. A Laplace prior on weights instead yields a sum of absolute values, an L1 penalty. The Beta example above uses a different prior on a bounded rate.

## 5. Visualization

![The prior peaks at one half and the posterior peaks at two thirds after seven successes and three failures.](outputs/rate-update.svg)

The horizontal axis contains possible success probabilities. The vertical axis is density. The posterior peak marks MAP. The posterior mean lies slightly to its left because the curve is asymmetric. [figure.py](figure.py) produces the plot using a normalized Beta density. Areas over intervals express posterior probability.

## 6. Build from scratch

### Train a multinomial ticket classifier

[main.py](main.py) supplies six short messages to [classifier.py](classifier.py).

| Cache tickets | Database tickets |
|---|---|
| `cache miss` | `query slow` |
| `cache slow` | `query lock slow` |
| `cache miss slow cache` | `query lock query` |

The tokenizer lowercases English text and keeps runs of letters and digits. Count documents to estimate class priors. Count token occurrences to estimate token probabilities. These denominators describe different experiments.

| Class | Documents | Tokens | cache | miss | slow | query | lock |
|---|---:|---:|---:|---:|---:|---:|---:|
| cache | 3 | 8 | 4 | 2 | 2 | 0 | 0 |
| database | 3 | 8 | 0 | 0 | 2 | 4 | 2 |

The model treats token draws as independent given the class and uses counts, ignoring word order. In real tickets, words often appear together. This simplifying assumption can make scores overconfident.

Let c be a class, w a word, N(c,w) its occurrence count, N(c) the total token count, V the number of distinct training tokens, and k a smoothing constant. Add k to each of V counts, increasing the denominator by kV.

```math
P(w\mid c)=\frac{N(c,w)+k}{N(c)+kV}.
```

At k = 1 this is Laplace smoothing. For the incoming ticket `miss slow`, each prior is 3/6. Both denominators are 8 + 1 × 5 = 13. The cache score is (1/2)(3/13)(3/13) = 9/338. The database score is (1/2)(1/13)(3/13) = 3/338. Normalizing gives 9/(9+3) = 75% for cache. The common multinomial coefficient cancels when comparing the classes.

**Smoothing and vocabulary.** The token `miss` exists in the training vocabulary but has zero occurrences in database tickets. A token like `timeout` appears in neither class, so the word model skips it. An all-unknown message falls back to class priors. With zero smoothing, `miss lock` is impossible under both classes. The code raises a clear exception instead of returning an arbitrary probability.

| k | P(miss token given cache) | P(cache given “miss slow”) |
|---:|---:|---:|
| 0 | 0.250000 | 1.000000 |
| 0.01 | 0.249689 | 0.995050 |
| 0.1 | 0.247059 | 0.954545 |
| 1 | 0.230769 | 0.750000 |
| 10 | 0.206897 | 0.545455 |

**Optional length feature.** A short message has one or two tokens. Two of the cache documents and one database document are short. Add one count to each of the two length categories. P(short given cache) = 3/5 and P(short given database) = 2/5. The extended score ratio becomes 9 × 3 to 3 × 2, giving 27/33 ≈ 81.82%. The feature uses length before unknown tokens are filtered. Length is related to the word counts, so a larger score alone cannot demonstrate better predictions.

### Sequential learning

Start a separate experiment with Beta(1, 1). Applying each batch to the previous posterior gives these results.

| Added successes | Added failures | Posterior | Mean | SD |
|---:|---:|---|---:|---:|
| 7 | 3 | Beta(8, 4) | 0.666667 | 0.130744 |
| 5 | 5 | Beta(13, 9) | 0.590909 | 0.102519 |
| 3 | 7 | Beta(16, 16) | 0.500000 | 0.087039 |
| 6 | 4 | Beta(22, 20) | 0.523810 | 0.076163 |

The four batches contain 21 successes and 19 failures. Applying them together gives Beta(1 + 21, 1 + 19). Addition makes order irrelevant under the shared-rate model. Replaying a batch would double-count evidence.

### Compare two variants

Use independent uniform priors for two success rates. Variant A has 50 successes in 1,000 trials, giving Beta(51, 951). B has 65 in 1,000, giving Beta(66, 936). Each Monte Carlo iteration draws one plausible rate from each posterior using the standard library's seeded beta sampler. The fraction of pairs with B above A estimates the posterior probability of superiority.

Relative lift for a sampled pair is (B − A)/A. Sort the lifts and read the 5th, 50th and 95th percentiles. The outer two form a central 90% credible interval. A lift of 30% on a 5% baseline corresponds to a new rate of 6.5%, a gain of 1.5 percentage points.

## 7. Code explanation

- [inference.py](inference.py) returns both branch weights. The evidence is their sum. If both vanish, conditioning is undefined. The frozen `BetaRate` dataclass returns a new instance per update, similar to a Java record with a method returning a new record.
- [classifier.py](classifier.py) uses `Counter` to aggregate occurrences, much like `Map.merge` in Java. Python's missing count lookup returns zero. The model keeps its training vocabulary fixed at prediction time.
- The unnormalized score for class c is its prior times a product of token probabilities. Taking a log replaces that product with a sum. For word w, its frequency in the incoming ticket is m(w).

```math
s_c=\ln P(c)+\sum_{w}m(w)\ln P(w\mid c).
```

- For the predicted label, the largest score suffices. To return probabilities, use the shifted softmax from Lesson 06. A log score of −∞ contributes zero. If all scores are −∞ the message is impossible. Ties resolve in sorted class order. A live router may need an explicit abstention policy instead.
- The Monte Carlo estimator has simulation standard error approximately √[p(1−p)/M] for M independent pairs and estimated probability p. More draws reduce computational noise. They supply no new customer observations.

| Operation | Time | Space |
|---|---|---|
| One binary update or one Beta count update | O(1) | O(1) |
| Fit T tokens and C classes | O(T + C log C), expected hash access | O(CV) worst-case counts plus the longest message |
| Predict L input tokens with U distinct known words | O(L + C(U + 1)) | O(L + C) |
| Simulate M paired draws and sort lifts | O(M log M) for fixed shapes | O(M) |

## 8. Execution

Use PowerShell from the learning project root. The application, diagram and unit tests use the standard library.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\07-bayes-theorem'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -m unittest discover -s $lab -v
```

Observed output for 100,000 simulated pairs with seed 42

```text
P(slow | miss) = 50.00% | P(slow) = 14.00%
P(miss | slow) = 71.43%
Ticket 'miss slow' | P(cache) 75.00% | with length 81.82%
7 successes in 10 | MLE 0.700000 | MAP 0.666667 | posterior mean 0.642857
Sequential = pooled: True | Beta(22, 20)
Posterior means | A 5.090% | B 6.587%
P(rate B > rate A) 92.541% | simulation SE 0.083%
Relative lift | median 29.59% | 90% interval [-3.63%, 75.19%]
```

The simulation standard error is about 0.083 percentage points. The wide relative lift interval includes zero. The input data leave room for a slightly worse B even though most posterior draws favor B. The [inference tests](tests/test_inference.py) and [classifier tests](tests/test_classifier.py) passed all 37 checks with and without site packages.

## 9. Production approach

[compare.py](compare.py) uses the optional packages in [requirements.txt](requirements.txt). Run the install command only when those packages are missing.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\compare.py"
```

```text
scikit-learn 1.10.0 | SciPy 1.18.1 | NumPy 2.5.5
MultinomialNB matched likelihoods, labels and probabilities for 10 messages at 4 smoothing levels.
SciPy matched four sequential posterior means and standard deviations.
P(B > A) | integration 92.448038% | simulation 92.541000%
Absolute gap 0.0930 percentage points | 1.12 simulation SEs
Integrated lift CDF matched the simulated 5th, 50th and 95th percentiles within 0.005.
```

The [scikit-learn multinomial model](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes) uses a matching token pattern, training vocabulary and smoothing constant. The comparison covers the word model. The extra length factor is tested separately against hand calculations. These checks verify implementation agreement. Six synthetic training messages cannot establish generalization or calibration.

For an independent numerical check, fix the B rate at b. The probability of A being lower is its cumulative distribution F_A(b). Weight by the B density f_B(b) and integrate over b from 0 to 1. This evaluates P(B > A) under the independent posteriors without random sampling. [SciPy's beta distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html) provides both functions. The comparison also checks the simulated lift quantiles by integrating the probability that B ≤ A(1 + lift).

A Bayesian 90% credible interval assigns 90% posterior probability to a range under a model and prior. A frequentist 90% confidence procedure covers a fixed parameter in 90% of repeated experiments under its assumptions. Frequentist methods can also quantify uncertainty. A Bayesian posterior can be summarized by a point estimate. The distinction is what the probability statement refers to.

## 10. Real-world applications

- **Trace diagnosis.** Re-estimate base rates when traffic shifts. Check that logging failures do not systematically hide cache status for one group. Association alone does not identify the cause of slowness.
- **Java ticket routing.** Version the tokenizer, vocabulary and label mapping. Expose a clear policy for unknown text and ties. Evaluate predictions on held-out labeled tickets before automating assignment.
- **Online experiments.** Define the randomization unit, meaningful improvement and decision rule before acting. Monitor repeat observations and drift. A posterior threshold such as 95% is a policy choice. Repeated monitoring still requires evaluating the operating characteristics of the chosen stopping rule.
- **Incremental updates.** Store the two shape parameters with an experiment identifier and deduplicate batch identifiers. The two-count update assumes the same underlying rate throughout.

[Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/bayes-theorem) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/07-bayes-theorem/code/bayes.py) · [Reference reasoning prompt](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/07-bayes-theorem/outputs/prompt-bayesian-reasoning.md)

[Previous · Probability & Distributions](../06-probability-and-distributions/README.md) · [Next · Optimization — Gradient Descent Family](../08-optimization/README.md)
