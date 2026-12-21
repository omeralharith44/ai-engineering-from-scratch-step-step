# 06 · Probability & Distributions

[Phase 01](../../ROADMAP.md#phase-01) · [Program](main.py) · [Distributions](probability.py) · [Sampling](sampling.py) · [Classifier](scoring.py) · [Library checks](compare.py) · [Model selection guide](outputs/skill-probability-reasoning.md)

## 1. The problem

The [XOR network](../05-chain-rule-and-autodiff/README.md) produced a score of +0.7713 for (0, 1). Its last operation was tanh, its targets were −1 and +1, and it minimized mean squared error. The sign selected the correct class. Reporting 77.13% confidence would give the number a meaning the experiment never established.

A backend faces a related problem. In a synthetic log, 14% of requests were slow. A routing service sees a cache miss before choosing a route. Using 14% for those requests hides a major source of variation.

## 2. The concept

Pick one of the 100 logged requests uniformly. Each row in the original log has probability 1/100. The **sample space** S consists of those 100 possible selections. An **event** is a subset, such as the requests marked slow. A **random variable** assigns a value to each possible selection. We will use a synthetic extra cost X of 100 ms on a slow request and 0 ms otherwise.

| Cache lookup | Fast | Slow | Total |
|---|---:|---:|---:|
| Hit | 76 | 4 | 80 |
| Miss | 10 | 10 | 20 |
| Total | 86 | 14 | 100 |

Counting works here because we chose records with equal weight. A probability model can also give different weights to different outcomes. Each weight must be nonnegative. The entire space has probability 1. Probabilities add across disjoint events. The complement of an event therefore has probability 1 minus the probability of that event.

Three distinct objects will appear in this lab.

- An empirical distribution describes the log we can see.
- A model proposes probabilities for outcomes under specified conditions.
- A simulation draws samples from a chosen model. Repeated samples fluctuate even when the model stays fixed.

## 3. Under the hood

### Follow the denominator

Dividing each cell by 100 gives a **joint distribution**. Adding across columns gives the **marginal** for each cache state. Adding down rows gives the marginal for each speed. A **conditional** distribution keeps one group and divides its cells by their own total.

```text
100 requests
  80 hits    -> 76 fast +  4 slow    ->  4 / 80 =  5% slow
  20 misses  -> 10 fast + 10 slow    -> 10 / 20 = 50% slow
All requests -> 86 fast + 14 slow    -> 14 /100 = 14% slow
```

The joint event “miss and slow” covers ten requests. If the cache outcome is already known to be a miss, the same ten requests now occupy half the relevant group. Conditioning changes which outcomes remain possible.

### Follow the classifier

A separate synthetic model assigns one exclusive route to a request. The order of the output vector is part of the service contract.

```text
Index                       0           1          2
Route                    local       remote       defer
Raw score                 1002        1001        1000
Subtract 1002                0          -1          -2
Exponentiate          1.000000    0.367879    0.135335
Divide by 1.503215    0.665241    0.244728    0.090031
```

The scores here are logits, raw real numbers intended for joint normalization. They are illustrative inputs, independent of the cache counts. The output defines the model's probabilities. The question of whether predictions near 0.67 are correct about 67% of the time requires calibration checks on unseen examples.

## 4. Mathematics

### 4.1 Joint, marginal, conditional and independent

Let A mean slow and B mean miss. The symbol ∩ means both events occur. The vertical bar in P(A | B) means we restrict attention to B. With N equally weighted records, let n(B) count the records in B. Dividing both counts by N leaves their ratio unchanged.

```math
P(A\mid B)
=\frac{n(A\cap B)}{n(B)}
=\frac{n(A\cap B)/N}{n(B)/N}
=\frac{P(A\cap B)}{P(B)}
=\frac{0.10}{0.20}=0.50
```

This ratio needs P(B) > 0. Reversing the condition changes the denominator to 14, giving P(B | A) = 10/14. Combining the two disjoint branches recovers the total slow rate, 0.80 × 0.05 + 0.20 × 0.50 = 0.04 + 0.10 = 0.14. Giving each branch equal weight would incorrectly give 27.5%.

For independence, learning B leaves P(A) unchanged. Multiply the conditional equation by P(B) to get P(A ∩ B) = P(A)P(B). Here 0.14 × 0.20 = 0.028, while the joint mass is 0.10. The table shows association. It cannot establish that a miss caused a delay.

For discrete variables U and V the cell in row i and column j is pᵢⱼ = P(U = i, V = j). The symbol Σ means sum over the indicated index. The marginals are rᵢ = Σⱼ pᵢⱼ and cⱼ = Σᵢ pᵢⱼ. Independence requires pᵢⱼ = rᵢ cⱼ in **every** cell. The second example in [main.py](main.py) constructs a 6 × 6 table for independent queue and shard assignments. The first row starts with 0.40 × 0.10 = 0.04. Summing that row gives 0.40 × 1 = 0.40.

### 4.2 Mass, density and accumulated area

A discrete **probability mass function** (PMF) gives P(X = k) for each allowed value k. All masses sum to 1. A continuous **probability density function** (PDF) gives density f(x), measured in inverse units of x. Tiny strips of width dx contribute area f(x) dx. Adding them in the limit gives the integral. The **cumulative distribution function** F(x) is the probability at or below x.

```math
P(a\le X\le b)=\int_a^b f(x)\,dx=F(b)-F(a)
\qquad\text{for a continuous density.}
```

For continuous uniform jitter between 0 and 0.5 seconds, the rectangle has width 0.5 s. To get area 1 its height must be 1/0.5 = 2 per second. From 0.1 to 0.2 s the width is 0.1 s, giving area 2 × 0.1 = 0.2. A point has width zero. A timer rounded to milliseconds groups a small interval into one reading, so that displayed value can repeat.

| Model | Support and rule | Interpretation |
|---|---|---|
| Bernoulli | P(1) = p and P(0) = 1 − p | One slow flag, p = 0.14 |
| Categorical | One of K labels with nonnegative masses pᵢ summing to 1 | One chosen route out of three |
| Discrete uniform | Each of K options has mass 1/K | Equal allocation across K replicas |
| Poisson | Nonnegative integer k, expected count λ per window | Number of arrivals per second in a constant-rate model |
| Continuous uniform | Height 1/(b − a) on [a,b], zero elsewhere | Bounded random delay |
| Normal | Bell curve centered at μ, width controlled by σ > 0 | Signed measurement noise |
| Exponential | Density λ exp(−λt) for t ≥ 0, λ > 0 per unit time | Waiting time in a homogeneous Poisson process |

For Poisson counts, k! multiplies the integers from 1 to k and 0! = 1. The constant e ≈ 2.71828 is the base of natural logarithms. The relative weights λᵏ/k! sum to the exponential series e^λ. Multiplying by e^(−λ) makes the total 1. With two expected arrivals in a one-second interval, three actual arrivals have mass

```math
P(K=3)=e^{-2}\frac{2^3}{3!}
=0.13533528\frac{8}{1\times2\times3}
\approx0.180447.
```

An expected count of zero puts all mass at zero. Under this model the count mean and variance both equal λ. A time-varying rate or bursts can make this model a poor description of production traffic.

### 4.3 Mean and spread

Write xᵢ for each possible cost and pᵢ for its mass. Repeating xᵢ in a log nᵢ times gives an average Σᵢ xᵢ nᵢ / N. Replacing nᵢ/N by pᵢ gives the expected value E[X], also called μ. Each signed deviation xᵢ − μ tells how far the cost lies from the center. Signed deviations average to zero, so we square them before averaging.

```math
\begin{aligned}
\mu &= \sum_i p_i x_i = 0.86(0) + 0.14(100)=14\text{ ms}\\
\mathrm{Var}(X) &= \sum_i p_i (x_i-\mu)^2\\
&=0.86(196)+0.14(7396)\\
&=168.56+1035.44=1204\text{ ms}^2\\
\sigma &= \sqrt{1204}\approx34.70\text{ ms}.
\end{aligned}
```

No request pays 14 ms. A second service charging exactly 14 ms every time would have the same mean and zero variance. Standard deviation σ brings the units back to milliseconds.

Expanding the square gives E[X²] − 2μE[X] + μ² = E[X²] − μ². Here 0.14 × 100² − 14² = 1400 − 196 = 1204. The implementation uses centered differences to reduce cancellation between two large numbers. A Bernoulli variable B has B² = B, so its variance is p − p² = p(1 − p). Scaling B by 100 multiplies the variance by 100².

For a continuous variable, replace mass pᵢ by f(x) dx and sum by integration. For U uniform on [0,1], E[U] = ∫₀¹ x dx = [x²/2]₀¹ = 1/2 and E[U²] = ∫₀¹ x² dx = [x³/3]₀¹ = 1/3. Thus Var(U) = 1/3 − 1/4 = 1/12.

### 4.4 A normal curve and a distribution of averages

Subtract μ and divide by σ to measure distance in standard deviations, z = (x − μ)/σ. The normal density at x is

```math
f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{z^2}{2}\right).
```

Squaring z gives the same height on both sides. The negative sign makes the height fall with distance. The factor 1/(σ√(2π)) keeps the area at 1 as the curve widens. Here π ≈ 3.14159. For μ = 0 and σ = 1, f(0) ≈ 0.398942 per unit. The areas within one, two and three standard deviations are approximately 68.27%, 95.45% and 99.73%. [normal_interval](probability.py) uses the standard library's error functions to evaluate the integral, subtracting small tail areas directly when both endpoints lie far to one side.

Consider a batch of n independent draws X₁ to Xₙ from one distribution with mean μ and finite, positive variance σ². Their mean is written X̄. Adding independent variables adds their variances. Dividing a quantity by n divides its variance by n².

```math
\bar X=\frac{X_1+\cdots+X_n}{n},\quad
E[\bar X]=\frac{n\mu}{n}=\mu,\quad
\mathrm{Var}(\bar X)=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n}.
```

The spread of the means is σ/√n. This identity holds for every n under these assumptions. The **central limit theorem** adds a shape statement. As n grows, the distribution of (X̄ − μ)/(σ/√n) approaches the standard normal. Individual inputs keep their original distribution. Repeating a single observation n times violates independence and gives no reduction in spread.

For uniform input, n = 30 predicts 1/√(12 × 30) = 1/√360 ≈ 0.0527. The simulation gives 0.0524. Thirty is an example, with no universal cutoff.

### 4.5 From logits to classification loss

The softmax of score zᵢ divides its positive weight exp(zᵢ) by the sum across all classes j. Subtracting the same number m from every logit multiplies all weights by exp(−m), which cancels. Set m to the maximum score so that the largest exponential is 1.

```math
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\qquad
\ln p_i=(z_i-m)-\ln\sum_j e^{z_j-m}.
```

The natural logarithm ln inverts exp. The ratio between the first two route probabilities is e^(1002 − 1001) = e. With s = [0, −1, −2], the log of the total weight is ln(1 + 0.367879 + 0.135335) ≈ 0.407606. The second log probability is −1 − 0.407606 = −1.407606.

Let qᵢ be target mass and pᵢ predicted mass. Cross-entropy is the expected surprise −ln pᵢ under q. Natural logs measure it in nats. A hard label y puts all target mass on one index. Only that term survives, giving the negative log-likelihood for this example.

```math
L=-\sum_i q_i\ln p_i=-\ln p_y
=\ln\sum_j e^{z_j}-z_y.
```

For target 1 the loss is 1.407606. For target 0 it is 0.407606. With equal scores for K classes each probability is 1/K and loss is ln K.

**Connection to Lesson 05.** Let W = Σⱼ exp(zⱼ). The derivative of ln W contributes 1/W and the derivative of W with respect to zᵢ contributes exp(zᵢ). The derivative of zᵧ is 1 at index y and 0 elsewhere. Therefore ∂L/∂zᵢ = pᵢ − qᵢ for this one-hot target. For target 1 the gradient is approximately [0.665241, −0.755272, 0.090031]. Its sum is zero, consistent with shift invariance. The tests check central differences and the comparison checks PyTorch autograd.

### 4.6 Ordered sequences

The probability of a sequence multiplies each token's probability **given its prefix**. This follows by applying P(A ∩ B) = P(A)P(B | A) repeatedly. The tokens can depend on one another.

```math
\ln P(t_1,\ldots,t_T)=\sum_{i=1}^T\ln P(t_i\mid t_1,\ldots,t_{i-1}).
```

Here tᵢ is token i and T is sequence length. A product of 50 factors of 0.01 is 10⁻¹⁰⁰, with log probability 50 × (−4.605170) ≈ −230.2585. At 200 factors the value 10⁻⁴⁰⁰ rounds to zero in binary64. The log probability −921.0340 still ranks candidates. Converting back can lose that distinction again. An impossible event has log probability −∞. A finite negative log probability that rounds to zero after exponentiation describes a different situation.

## 5. Visualization

![Four histograms on the same scale. The center remains near one half as batch size grows and the distribution of means narrows.](outputs/means.svg)

Every bar represents a bin of width 1/40. A bin containing 250 of 10,000 means has mass 0.025 and height 0.025 ÷ 0.025 = 1. A taller bin can have density above 1 while the total area stays 1. The dashed line marks the population mean. [figure.py](figure.py) reconstructs the image from the same seeded samples as the application.

## 6. Build from scratch

The main program, simulations, diagram and tests use the Python standard library.

1. [main.py](main.py) normalizes the four request counts by their grand total. [probability.py](probability.py) checks nonnegative masses and unit total, then extracts both marginals. The conditional function rejects an empty conditioning event.
2. [scoring.py](scoring.py) shifts scores, computes their log probabilities, then selects the target. Exponentiation is only needed for displaying probabilities or sampling. The sequence scorer chooses the highest log total before converting the winner back.
3. [sampling.py](sampling.py) takes an explicit random generator. Uniform draws U lie in [0,1). The categorical sampler turns cumulative masses into interval boundaries. With probabilities [0.6, 0.3, 0.1], the intervals are [0, 0.6), [0.6, 0.9) and [0.9, 1). A draw of 0.70 selects index 1. A draw exactly on a boundary goes right, skipping empty intervals.
4. For uniform jitter use a + (b − a)U. For a Bernoulli flag return 1 when U < p. For normal noise the Box–Muller transform combines two independent uniform draws U and V. A random angle 2πV and radius √(−2 ln(1 − U)) produce a standard normal coordinate by multiplying the radius by the cosine of the angle. Multiply by σ and add μ to get the desired center and scale. The quantity 1 − U stays positive.
5. To sample exponential waiting times, integrate the density to get F(t) = 1 − exp(−λt). Set F(t) = U. Moving terms gives exp(−λt) = 1 − U. Apply ln and divide by −λ to obtain t = −ln(1 − U)/λ. At U = 0.5 and λ = 2 per second this gives ln(2)/2 ≈ 0.3466 s. The simulated mean for 10,000 draws was 0.4960 s, near 1/λ = 0.5 s.

The waiting-time histogram compares observed fractions to **integrated** density. The exact mass in [a,b) is exp(−λa) − exp(−λb). The first bin gives 1 − exp(−0.5) ≈ 0.3935 and the observed fraction was 0.3929. The final bin includes the entire tail. Both columns sum to one before rounding.

## 7. Code explanation

The central calculation in [log_softmax](scoring.py) is short.

```python
peak = max(logits)
shifted = [score - peak for score in logits]
winner = shifted.index(0.0)
rest = math.fsum(math.exp(s) for i, s in enumerate(shifted) if i != winner)
log_total = math.log1p(rest)
return [s - log_total for s in shifted]
```

- Subtracting the maximum controls overflow. The [course page](https://aiengineeringfromscratch.com/learn/math-foundations/probability-and-distributions) uses exp(102) to illustrate overflow. That depends on the numeric format. In this Python environment exp(102) was about 1.9863 × 10⁴⁴. exp(1002) raised OverflowError.
- There is at least one zero after shifting. Its exponential is exactly one. Remove one occurrence and sum the others with `math.fsum`. A second tied maximum still contributes one.
- `math.log1p(rest)` computes ln(1 + rest) accurately even when adding a tiny value to 1 would round back to 1. Keeping the subtraction in shifted coordinates also preserves ln 2 for equal logits of 10²⁰.
- For [0, −1000], the second probability rounds to zero. Taking its logarithm afterward fails. The second shifted score minus the log normalizer remains −1000, so loss is 1000.
- Java's `Math.exp` and `Math.log1p` express the same operations on doubles. Python lists accept negative indices, so target −1 would silently choose the last class. Validate the index before lookup. Python's `zip` can silently stop at the shorter input, so the moment function verifies lengths. The immutable `SequenceScore` dataclass plays a role similar to a Java record.

| Operation | Time | Additional space including outputs |
|---|---|---|
| Validate an R × C table and obtain marginals | O(RC) | O(RC) for the flattened validation list, plus O(R + C) totals |
| Compute moments over K values | O(K) | Constant number of running sums |
| Score K classes | O(K) | O(K) |
| Draw D categorical samples with cumulative weights | O(K + D log K) | O(K + D) |
| Compute M means of n fresh draws | O(Mn) | O(M) for the stored means |
| Score C sequences with T tokens in total | O(T) | O(C) totals |

## 8. Execution

Use PowerShell from the learning project root. The `-S` switch excludes site packages and `-B` prevents bytecode writes.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\06-probability-and-distributions'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -m unittest discover -s $lab -v
```

Observed default output

```text
Slow | all 14% | hit 5% | miss 50%
Cache and speed independent: False
Penalty | mean 14.00 ms | variance 1204.00 ms^2 | SD 34.70 ms
Uniform jitter | density 2.0/s | P(0.1 to 0.2 s) 20.0%
Normal noise | P(within one SD) 68.2689%
Poisson arrivals | P(three in one second) 0.180447
Route probabilities | 0.665241 0.244728 0.090031
Loss | target 0 0.407606 | target 1 1.407606
Rare target | probability 0.0 | loss 1000.0
```

The detailed run used a local seed of 42. Of 10,000 categorical draws, the route counts were [6610, 2454, 936]. The sampled slow rate was 0.1419. The normal sample had mean −0.0119 and standard deviation 0.9973. Repeated simulation is a check on the implementation, independent of whether the chosen model describes real traffic.

| Draws per mean | Observed center | Observed SD | Theoretical SD |
|---:|---:|---:|---:|
| 1 | 0.5003 | 0.2877 | 0.2887 |
| 2 | 0.5014 | 0.2023 | 0.2041 |
| 5 | 0.4998 | 0.1286 | 0.1291 |
| 30 | 0.5003 | 0.0524 | 0.0527 |

All 41 software tests passed. The [event tests](tests/test_probability.py) include impossible conditions, nonrectangular tables and equal marginals with different joint distributions. The [sampling tests](tests/test_sampling.py) force exact boundaries and check empirical masses. The [scoring tests](tests/test_scoring.py) cover extreme offsets, ties, negative indices, underflow and gradients.

## 9. Production approach

The optional [comparison](compare.py) uses the versions in [requirements.txt](requirements.txt). Install them inside the project environment only if missing.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\compare.py"
```

```text
NumPy 2.5.5 | PyTorch 2.15.0+cpu | CPU float64
NumPy matched both marginals, penalty moments and 40000 sample means.
PyTorch matched 12 Poisson masses and three normal areas.
Classes 3 | target 1 | Python 1.407605964 | PyTorch 1.407605964
Classes 5 | target 3 | Python 0.420881200 | PyTorch 0.420881200
Classes 2 | target 1 | Python 1000.000000000 | PyTorch 1000.000000000
Classes 2 | target 0 | Python 0.693147181 | PyTorch 0.693147181
All probabilities, log probabilities, losses and logit gradients matched.
```

NumPy aggregates the same records and reshapes the same random stream into batches. PyTorch checks the code against distribution functions and gradients. The five-class input from the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/probability-and-distributions) is [2.0, 0.5, −1.0, 3.0, 0.1]. Its correct class is zero-based index 3. The loss 0.420881200 agrees with the rounded course result of 0.421.

For a batch of exclusive labels, pass raw logits of shape [batch, classes] and integer class indices of shape [batch] to [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html). Passing softmax probabilities there would apply normalization a second time and change the objective. The comparison uses single unbatched vectors and scalar targets.

A service needs a versioned class order, documented units, held-out checks of calibration and drift monitoring. Keep joint frequencies separate from conditional probabilities in metrics. Account for repeated clients, bursts and correlated requests before applying the independent-batch calculation. The table check compares exact model probabilities up to numeric tolerance. Statistical inference about a population from a finite log requires more evidence.

## 10. Real-world applications

- **Routing in a Java service.** Separate request group sizes from slow counts. Aggregate their counts before calculating a global rate. Preserve the label order when mapping model output to an enum.
- **Single-label classification.** Model one exclusive choice with a categorical distribution. Independent yes/no flags have a different output contract and may be true at the same time.
- **Token prediction.** The next-token distribution is conditional on the prefix. Picking the largest entry always selects a mode. Sampling allows lower-probability continuations. Log scores let the model compare full paths even when both raw products round to zero.
- **Batch training.** The smaller spread of independent averages helps explain why batch gradients can fluctuate less. Duplicate records and shared sources can weaken this effect.

[Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/probability-and-distributions) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/06-probability-and-distributions/code/probability.py) · [Reference selection guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/06-probability-and-distributions/outputs/skill-probability-reasoning.md)

[Previous · Chain Rule & Automatic Differentiation](../05-chain-rule-and-autodiff/README.md) · [Next · Bayes' Theorem & Statistical Thinking](../07-bayes-theorem/README.md)
