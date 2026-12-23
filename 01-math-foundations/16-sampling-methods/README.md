# 16 · Sampling Methods

[Curriculum](../../ROADMAP.md#phase-01) · [Service and token demos](main.py) · [Experiments](experiments.py) · [Sampling strategy guide](outputs/skill-sampling-strategy.md)

## 1. The problem

A replay system deliberately spends half its budget on slow requests. The team wants enough examples to debug them. An engineer averages the replay times and reports about 70 ms as the expected service latency. The service actually averages 30 ms under the traffic model below.

| Request type | Service share | Replay probability | Time distribution | Mean |
| --- | ---: | ---: | --- | ---: |
| Fast | 90% | 50% | Uniform from 10 to 30 ms | 20 ms |
| Slow | 10% | 50% | Uniform from 110 to 130 ms | 120 ms |

The [previous lab](../15-statistics-for-ml/README.md) studied uncertainty around an estimate. Here, collecting more replay data can make the estimate converge very precisely to the wrong target. The first job is to specify the distribution that answers the question.

The same distinction appears during token generation. A model supplies a score for each possible next token. A decoding policy changes the distribution that turns those scores into one decision. This lab uses ten fixed scores to isolate that decision.

## 2. The concept

Sampling means drawing an outcome according to a probability law. It helps to distinguish three goals.

- **Generation** asks for an outcome. Examples include a simulated request duration, Gaussian noise or a token ID.
- **Estimation** asks for a quantity such as a mean under a chosen distribution. We can sometimes estimate it using observations from another distribution.
- **Inference** can require exploring a density known only up to a multiplicative constant. A Markov chain can target that density with correlated draws.

A probability mass is the chance of a discrete value. A continuous density gives probability through area over an interval. A density can exceed one while still integrating to one.

## 3. Under the hood

```mermaid
flowchart TD
    U[Seeded uniform draws] --> I[Invert a CDF]
    U --> R[Propose a point and test its height]
    U --> N[Box-Muller normal noise]
    U --> T[Select a cumulative probability interval]
    N --> M[Propose a Markov chain step]
    N --> Z[Transform noise using learned parameters]
    L[Token logits] --> S[Temperature and softmax]
    S --> F[Filter and renormalize]
    F --> T
    Q[Replay observations] --> W[Weight by target over proposal]
    W --> E[Estimate service mean]
```

The only random primitive in the core is `random.Random.random()`. A local seed reproduces a stream without changing global state. Different language runtimes can produce different streams from the same seed. Pass identical uniforms or identical noise to two implementations to isolate arithmetic differences.

## 4. Mathematics

### Uniform draws and inverse transforms

Let $U$ be uniform on $[0,1)$. Equal-length intervals have equal probability. A continuous uniform draw on an interval of width $b-a$ is $a+(b-a)U$. For $a=10$, $b=30$ and $U=0.75$, the result is $10+20(0.75)=25$ ms. For $m$ equally likely categories, the ideal index is $\lfloor mU\rfloor$ starting at zero.

The cumulative distribution function (CDF) is $F(x)=P(X\le x)$. Inverting an increasing continuous CDF works because

```math
P(F^{-1}(U)\le x)=P(U\le F(x))=F(x).
```

For a discrete distribution, accumulate the masses and choose the first cumulative total strictly greater than $U$. With probabilities $(0.5,0.3,0.2)$ the intervals are $[0,0.5)$, $[0.5,0.8)$ and $[0.8,1)$. A draw of 0.5 belongs to the second. An outcome with probability zero has no interval.

**Exponential waiting times.** Let $\lambda>0$ be the rate per time unit. The CDF is $1-e^{-\lambda x}$ for $x\ge0$. Solve for the waiting time.

```math
u=1-e^{-\lambda x}
\quad\Rightarrow\quad
1-u=e^{-\lambda x}
\quad\Rightarrow\quad
x=-\ln(1-u)/\lambda.
```

At $\lambda=1/40$ per millisecond, the mean is 40 ms. For $u=0.5$, the result is $40\ln2=27.726$ ms. This is the median. `-math.log1p(-u)` retains precision for very small $u$.

**Heavy tails.** For a standard Cauchy variable, $F(x)=1/2+\arctan(x)/\pi$. Subtract one half, multiply by $\pi$ and take the tangent to get $x=\tan(\pi(u-1/2))$. Its quartiles are -1, 0 and 1. Its population mean and variance do not exist. Validate the median and the tail probability $P(|X|>10)=1-2\arctan(10)/\pi\approx0.06345$.

**Normal noise.** Box–Muller uses two independent uniforms. A circularly symmetric standard Gaussian pair has a uniform angle and radius with survival probability $P(R>r)=e^{-r^2/2}$. Solving for the radius gives

```math
R=\sqrt{-2\ln U_1},\quad \theta=2\pi U_2,\quad
Z_1=R\cos\theta,\quad Z_2=R\sin\theta.
```

Both coordinates are independent standard normals in exact arithmetic. With $U_1=e^{-1/2}$ and $U_2=1/4$, the radius is 1 and the angle is $\pi/2$, giving $(0,1)$ up to rounding. Avoid zero at logarithm inputs.

### Rejection sampling

Let $p$ be the target density and $q$ an easy proposal. Choose $M$ such that $p(x)\le Mq(x)$ everywhere. Draw $X$ from $q$ and independently draw $U$ uniformly. Keep $X$ if $U<p(X)/(Mq(X))$. The joint density of a proposal and acceptance is $q(x)p(x)/(Mq(x))=p(x)/M$. For normalized $p$ the acceptance probability is $1/M$, so conditioning on acceptance recovers $p$.

For Beta(2, 5) on the unit interval use a uniform proposal with $q(x)=1$. Its density and derivative are

```math
p(x)=30x(1-x)^4,\qquad p'(x)=30(1-x)^3(1-5x).
```

The endpoints have zero density and the interior maximum is at $x=1/5$. The envelope height is $30(0.2)(0.8)^4=2.4576$. Expected acceptance is $1/2.4576=0.4069$. At $x=0.5$ the density is $15/16=0.9375$, so accept if $U<0.9375/2.4576\approx0.3815$.

Our rectangle routine takes a height, which equals $M$ here because the interval has width one. More generally, the acceptance rate is area under the curve divided by rectangle area. This also works with an unnormalized density. For the truncated normal example, $e^{-x^2/2}$ on $[-1,2]$ fits under height 1. The output distribution is the normal conditioned on that interval.

### Importance weighting and stratification

Write $p$ for service traffic, $q$ for replay traffic and $f(x)$ for measured latency. Only the traffic shares change in this example. The conditional time distributions within each type stay the same. Require $q(x)>0$ wherever the target contributes to the estimate.

```math
\begin{aligned}
E_p[f(X)] &= \int f(x)p(x)\,dx
=\int f(x)\frac{p(x)}{q(x)}q(x)\,dx,\\
w_i &= p(x_i)/q(x_i),\\
\hat\mu &= \frac1n\sum_i w_i f(x_i),\qquad
\hat\mu_{\rm SN}=\frac{\sum_i w_i f(x_i)}{\sum_i w_i}.
\end{aligned}
```

The ordinary estimate uses normalized probabilities. Self-normalization cancels an unknown common multiplier and can be biased for finite samples. Weighting changes contributions to a statistic. It leaves the original observations intact.

- Service mean is $0.9(20)+0.1(120)=18+12=30$ ms. Replay mean is $0.5(20)+0.5(120)=70$ ms.
- The fast weight is $0.9/0.5=1.8$. The slow weight is $0.1/0.5=0.2$.
- One fast and one slow observation at their respective means give $(1.8(20)+0.2(120))/2=(36+24)/2=30$ ms.
- A useful weight concentration diagnostic is $ESS_w=(\sum_i w_i)^2/\sum_i w_i^2$. In this pair $ESS_w=4/(3.24+0.04)\approx1.22$. It does not measure chain autocorrelation or certify accuracy.

**Stratified sampling** fixes how many observations come from each group. With equal allocation, compute the two sample means separately, then combine them with service shares $0.9\bar x_{fast}+0.1\bar x_{slow}$. An unweighted average would still target the replay mix. Choosing allocation matters. The implementation also partitions an integration interval into equal-width strata and samples once inside each.

### Monte Carlo integration

For $X$ uniform on $[a,b]$, the density is $1/(b-a)$. Multiplying the expectation of $f(X)$ by the interval width gives the integral.

```math
I=\int_a^b f(x)\,dx=(b-a)E[f(X)]
\approx\frac{b-a}{n}\sum_{i=1}^n f(a+(b-a)U_i).
```

For $f(x)=\sin x$ on $[0,\pi]$, the exact area is $[-\cos x]_0^\pi=1-(-1)=2$. Since the average of $\sin^2 x$ over this interval is $1/2$, the variance of $\pi\sin X$ is $\pi^2/2-4$. The root mean squared error (RMSE) of the independent estimator is $\sqrt{(\pi^2/2-4)/n}$. A hundred times the draws reduces that scale by ten. Individual runs can fluctuate. We use 32 seeds per size and the same seeds across sizes.

For a second estimate, draw $(x,y)$ uniformly from the unit square. The part inside $x^2+y^2\le1$ has area $\pi/4$. Four times the fraction of hits estimates $\pi$.

### Markov chain Monte Carlo

Suppose the target is $p(x)=h(x)/Z$, where $h$ is a positive score and $Z$ is an unknown normalizing constant. A Markov chain chooses its next state from the current one. Metropolis–Hastings proposes $y$ from $q(y\mid x)$ and accepts with probability

```math
\alpha(x,y)=\min\left(1,\frac{h(y)q(x\mid y)}{h(x)q(y\mid x)}\right).
```

The constant cancels. Multiplying by $p(x)q(y\mid x)$ gives the smaller of the two directional probability flows. That expression is symmetric, establishing detailed balance and invariance of the target. Convergence also requires a chain that can explore the target adequately.

A centered Gaussian random walk has symmetric proposal density. For a move from score 8 to score 2 the acceptance chance is $2/8=0.25$. A rejection records the previous state again. Keeping only moves would distort the occupancy. The implementation compares $\ln U$ with $\min(0,\ln h(y)-\ln h(x))$ to avoid forming huge or tiny densities.

Use this two-dimensional log density up to an additive constant.

```math
\ell(x,y)=-\tfrac12(x^2y^2+x^2+y^2-8x-8y).
```

Swapping $x$ and $y$ preserves it, so $P(x>y)=1/2$. That gives a useful diagnostic independent of the unknown normalization. Compare proposal standard deviations of 0.05, 1 and 6 from the same starting state $(1,3)$ with a common stream of proposal noise. Discard 2,000 steps and keep 12,000. This warmup is an experiment setting, not a guarantee. The lag-one correlation compares consecutive values of $x-y$.

**Gibbs sampling** can use the same target. Hold $y$ fixed and collect the terms in $x$.

```math
(1+y^2)x^2-8x=(1+y^2)\left(x-\frac4{1+y^2}\right)^2-\frac{16}{1+y^2}.
```

The last term is constant with respect to $x$. The conditional distribution is normal with mean $4/(1+y^2)$ and variance $1/(1+y^2)$. For $y=1$, draw $x$ with mean 2 and SD $1/\sqrt2$. Draw $y$ using this new $x$ and the same formula with the variables swapped. One pair of updates is a sweep. Exact conditional updates require no rejection step. Consecutive states can still be strongly correlated.

A separate Gaussian example specifies marginal variance one and correlation $\rho=0.8$. Its conditional mean is $\rho$ times the other coordinate and conditional SD is $\sqrt{1-\rho^2}=0.6$.

### Temperature, top-k and top-p

A logit $z_i$ is an unconstrained score for token $i$. Choose the ten token weights $(40,25,12,8,5,4,2,2,1,1)$, which sum to 100. Use their natural logs as logits. At temperature $T=1$, softmax recovers the original proportions. For $T>0$, subtract the largest logit $m$ before scaling.

```math
P_T(i)=\frac{\exp((z_i-m)/T)}{\sum_j\exp((z_j-m)/T)}.
```

Each probability ratio is $(w_i/w_j)^{1/T}$ for these original weights $w$. The first two have ratio $40/25=1.6$ at $T=1$. At $T=0.5$, that becomes $1.6^2=2.56$. Lower temperature concentrates the distribution. Larger temperature flattens it. The lab implements $T=0$ as an explicit greedy branch. For tied maxima it chooses the first ID.

**Top-k** keeps a fixed count of the largest scores. With $k=3$ the retained weights total 77. The probabilities become $(40/77,25/77,12/77)$. The first two cover $65/77\approx0.8442$, so $U=0.81$ selects `service`, the second token.

**Top-p**, or nucleus sampling, uses the shortest descending prefix reaching at least the requested probability mass. At $p=0.90$ the cumulative masses are 0.40, 0.65, 0.77, 0.85 and 0.90. The fifth token is included. After dividing by 0.90, the first two cover $65/90=0.7222$ and the first three cover $77/90=0.8556$. The same draw 0.81 selects `returns`, the third token.

Our combined policy scales first, filters by k, then applies the nucleus threshold to the remaining mass. It restores original token IDs before drawing. Changing this order can change the distribution. The four comparison policies each vary one setting. They use the same sequence of uniforms at each seed.

### Differentiating a sampled value

Let $\mu$ be a Gaussian mean and $v=\ln(\sigma^2)$ the log variance. Draw standard normal noise $\epsilon$ independent of the parameters. Hold it fixed while differentiating.

```math
z=\mu+e^{v/2}\epsilon,\qquad
\frac{\partial z}{\partial\mu}=1,\qquad
\frac{\partial z}{\partial v}=\tfrac12e^{v/2}\epsilon.
```

At $\mu=2$, $v=\ln4$ and $\epsilon=-0.5$, the SD is 2. The draw is $2+2(-0.5)=1$. The derivatives are 1 and -0.5. This is the reparameterization used in a Gaussian latent variable. Drawing new noise for every finite-difference evaluation would confound parameter changes and randomness.

A hard categorical choice uses an index. It stays constant over intervals of score values, so its ordinary derivative cannot supply a useful gradient. Draw independent $U_i$ strictly inside the unit interval and form noise $g_i=-\ln(-\ln U_i)$. **Gumbel-max** returns the index maximizing $z_i+g_i$. **Gumbel-Softmax** relaxes it to a vector $y=\operatorname{softmax}((z+g)/\tau)$ for $\tau>0$. Holding the noise fixed and reducing $\tau$ sharpens the soft vector while keeping its winning index. This relaxation temperature has a different role from decoding temperature, which changes token probabilities before the draw.

For a linear score $L=\sum_i r_i y_i$ with fixed coefficients $r_i$, differentiating the softmax gives $\partial L/\partial z_i=y_i(r_i-L)/\tau$. A straight-through computation uses a hard one-hot vector in the forward pass and the relaxed derivative on the backward pass. This gradient proxy can be biased. The demonstration checks the proxy algebra with common noise.

## 5. Visualization

The Cauchy histogram keeps the full sample count in its denominator even though the horizontal axis shows only the central region. This preserves the displayed probability mass. The Beta histogram counts accepted observations.

![Histograms against theoretical Cauchy and Beta densities.](outputs/densities.png)

The root mean squared error uses the average squared distance of each estimate from the exact integral, followed by a square root. The dashed curve is the theoretical error scale for independent uniform draws.

![RMSE for three Monte Carlo budgets across 32 seeds.](outputs/integration-error.png)

In the first column, the chain accepts 93.43% of proposals yet spends only 0.12% of its retained steps above zero in the lower trace. The middle column visits both regions. Long flat segments in the final trace show repeated rejections. One proportion near 50% cannot establish convergence.

![Retained states, first 200 steps and full contrast traces for three proposal scales.](outputs/chain-mixing.png)

## 6. Build from scratch

[The sampling primitives](sampling.py) use local random streams and explicit transformations. With the lab directory on the import path, two representative replay observations reproduce the service estimate.

```python
from sampling import importance, exponential_quantile

result = importance([(20.0, 1.8), (120.0, 0.2)])
print(result.raw, result.weighted, result.normalized)
print(round(exponential_quantile(0.5, 1 / 40), 3))
```

The decoder separates building a distribution from locating a draw. This makes a single decision reproducible without assuming that two random number generators agree.

```python
from decoding import LOGITS, WORDS, categorical, distribution

for options in ({"k": 3}, {"p": 0.9}):
    probabilities = distribution(LOGITS, **options)
    token = categorical(probabilities, 0.81)
    print(WORDS[token], round(sum(probabilities), 6))
```

The sampler in [chains.py](chains.py) accepts a callable log density. A Java counterpart could use `DoubleBinaryOperator`. A record can store the states and acceptance count. Here frozen dataclasses make those results explicit and a Python function supplies the target directly.

## 7. Code explanation

- [sampling.py](sampling.py) validates quantile endpoints and proposal budgets. The rejection sampler checks the envelope at each proposal. A mathematically valid bound across the entire support is still the caller's responsibility.
- [main.py](main.py) streams measurements and weights together. It assigns different replay probabilities to the two types but preserves each conditional distribution. It also runs the fixed allocation separately.
- [decoding.py](decoding.py) uses the maximum shift from [Numerical Stability](../13-numerical-stability/README.md). A stable sort preserves input order for ties. The cumulative comparison skips zero masses. If rounding leaves a tiny gap at one, the last positive ID is the fallback.
- [chains.py](chains.py) caches the current log density and records every retained state. The Gibbs implementation draws two independent normals for each sweep and uses the newly updated first coordinate in the second conditional.
- [experiments.py](experiments.py) compares errors across seeds and step scales. [figures.py](figures.py) rebuilds plots from those same experiments and writes the [20 token sequences](outputs/token-sequences.txt).

For $n$ draws, $V$ tokens, acceptance probability $a$ and $w$ warmup iterations, the main costs are as follows. Assume constant-cost functions and fixed dimension.

| Operation | Time | Extra space including outputs |
| --- | --- | --- |
| One inverse transform or Box–Muller pair | $O(1)$ | $O(1)$ |
| Rejection for $n$ kept points | Expected $O(n/a)$ before the budget cap | $O(n)$ |
| Streaming importance estimate or integral | $O(n)$ | $O(1)$ |
| Metropolis or Gibbs path | $O(n+w)$ | $O(n)$ |
| Temperature and cumulative draw | $O(V)$ | $O(V)$ |
| Either sorting filter in this lab | $O(V\log V)$ | $O(V)$ |

A static probability table can reuse a precomputed CDF and binary search. Model logits in a real decoder typically change after every token. Partial selection can reduce the cost of finding a small top k.

## 8. Execution

Run from the learning project root in Windows PowerShell. The core scripts and unit tests work without site packages. [requirements.txt](requirements.txt) records the environment for plots and comparisons.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\16-sampling-methods'
& $python -B -S "$lab\main.py"
& $python -B -S "$lab\experiments.py"
& $python -B -S -m unittest discover -s $lab
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m unittest discover -s $lab -v
```

### Replay, token selection and gradient paths

```text
Request latency | service mix 90/10 | replay probabilities 50/50
Exact=30.000 ms  raw=69.856  weighted=30.111  self-normalized=30.015
Weight ESS=6112.8 of 10000  fixed strata=30.092 ms
Fixed logits | 10 tokens, 5 runs, 20 draws per run
Rule       kept   P(the)   distinct runs   unique tokens   draw 0.81
Greedy        1   1.0000        1/5           1/10         the
T=0.7        10   0.5217        5/5           6/10         returns
Top-k=3       3   0.5195        5/5           3/10         service
Top-p=0.9     5   0.4444        5/5           5/10         returns
Gaussian | z, dz/dmu, dz/dlogvar = (1.0, 1.0, -0.5)
Gaussian | sampled epsilon=1.6747  z=5.3495
Gumbel | tau=1  hard=1  soft=(0.2020894, 0.7469843, 0.0509263)  gradient sum=1.2e-16
Gumbel | tau=0.2  hard=1  soft=(0.0014472, 0.9985513, 1.5e-06)  gradient sum=-6.4e-16
```

The 50/50 replay values refer to sampling probabilities. Realized counts fluctuate. The separate fixed allocation uses exactly 5,000 requests of each type. The unweighted mean answers a different traffic question. Different token sequences measure variety only. A fixed score vector has no language context.

### Distribution and integration experiments

```text
Cauchy | median=-0.0050  P(abs(X)>10)=0.0662  theory=0.0635
Beta(2,5) | mean=0.2866  proposals=24790  acceptance=0.4034  theory=0.4069
Exponential | mean=40.185 ms  theory=40 ms
Truncated normal [-1,2] | mean=0.2419  acceptance=0.6831
Quarter circle | n=100000  pi estimate=3.13784
Integral of sin on [0, pi] | exact=2  seeds=32
      n    seed 0      RMSE    theory
   1000  1.992136  0.034402  0.030575
  10000  2.007041  0.009260  0.009669
 100000  1.996149  0.002735  0.003057
100 points | stratified=False  SD across 400 estimates=0.103207
100 points | stratified=True   SD across 400 estimates=0.001963
2D target | 2000 warmup, 12000 retained states
MH scale=0.05 | accept=0.9343  lag1(x-y)=0.9980  P(x>y)=0.0012
MH scale=   1 | accept=0.2944  lag1(x-y)=0.9783  P(x>y)=0.5190
MH scale=   6 | accept=0.0290  lag1(x-y)=0.9757  P(x>y)=0.4923
Gibbs target  | lag1(x-y)=0.8891  P(x>y)=0.4880
Gibbs Gaussian | correlation=0.8032  target=0.8
```

In the stratification study the same budget of 100 function evaluations covers every subinterval once. The reduction in spread is specific to this smooth integrand and design. In the chain study, positive and negative differences identify the two sides of the diagonal. Strong dependence leaves far fewer independent equivalents than the count of retained states suggests.

All 57 distinct [sampling](tests/test_sampling.py), [chain](tests/test_chains.py) and [decoding](tests/test_decoding.py) tests passed with and without site packages. They include invalid probabilities, exact boundaries, ties, unsupported traffic mixes, exhausted proposal budgets, extreme logits, shared-noise derivatives and repeated states.

## 9. Production approach

[compare.py](compare.py) evaluates identical input values against scientific libraries on CPU.

```text
SciPy | 999 points each for Cauchy and exponential quantiles and Beta density
Maximum empirical CDF gap | Cauchy=0.00811  Beta=0.00899
NumPy and SciPy | 400 decoding distributions, largest gap=5.55e-16, 4000 shared draws
PyTorch | 40 Gaussian draws and derivative pairs, largest gap=6.94e-18
PyTorch | 80 shared-noise straight-through checks, largest gradient gap=2.22e-15
```

- The [SciPy Cauchy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.cauchy.html) and [Beta](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html) comparisons separate pointwise arithmetic from empirical distribution checks. The latter measure finite-sample discrepancies.
- Use log weights and stable normalization when ratios span many orders of magnitude. The teaching code assumes moderate, representable weights. Missing support cannot be repaired by normalization.
- For consequential chain estimates inspect multiple dispersed chains, effective sample sizes, convergence diagnostics and Monte Carlo errors. [Stan's analysis guide](https://mc-stan.org/docs/reference-manual/analysis.html) covers these checks. A single warmup length or a fixed acceptance percentage is not a universal rule.
- Confirm the precise filter order, score masking, minimum token count, randomness and stopping rules for a real decoder. [Generation settings](https://huggingface.co/docs/transformers/en/main_classes/text_generation) can include more transformations than these examples.
- The PyTorch comparison implements the [straight-through expression](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gumbel_softmax.html) directly so both programs use identical noise. The check covers the derivative of a linear objective through the relaxed path. It cannot establish that a biased estimator is suitable for a particular training task.

## 10. Real-world applications

For inference monitoring, store the sampling probability and traffic class with each measured request. In a Java service this permits replay analysis with the original traffic mix and a separate slow-path report. A recorder that drops some request types completely cannot estimate their contribution.

In a decoder, policy controls which tokens may appear next. A learned model recomputes scores with context. In a [variational autoencoder](https://arxiv.org/abs/1312.6114), a differentiable transform moves parameter dependence outside an independent noise source. [Gumbel-Softmax](https://arxiv.org/abs/1611.01144) supplies a related relaxation for categorical variables. Diffusion systems start from noise and apply learned reverse updates. Training and deploying these models belong to later labs.

This lab follows the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/sampling-methods) and [reference folder](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods). The [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods/docs/en.md) request five runs of 20 tokens. The [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods/code/sampling.py), [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods/code/sampling.ts) and [Julia](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods/code/sampling.jl) demos show shorter runs. This lab uses the longer specification and the two-dimensional target from the notes. The service example has full proposal coverage. A bounded uniform proposal, as used for a normal expectation in the reference demo, misses the Gaussian tails. The [reference strategy guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods/outputs/skill-sampling-strategy.md) informed the local checklist.

[Previous · Statistics for ML](../15-statistics-for-ml/README.md) · [Next · Linear Systems](../17-linear-systems/README.md)
