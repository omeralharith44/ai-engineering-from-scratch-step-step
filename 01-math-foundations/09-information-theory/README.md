# 09 · Information Theory — Entropy and KL Divergence

[Phase 01](../../ROADMAP.md#phase-01) · [Program](main.py) · [Distributions](information.py) · [Classifier](classification.py) · [Metric guide](outputs/skill-information-theory.md)

## 1. The problem

The [previous lab](../08-optimization/README.md) trained a model on seven successes and three failures. After 80 full-batch updates it returned a success probability of 0.699979 and a mean loss of 0.610864. Would a longer run drive that loss to zero?

The model emits **the same probability for every request**. At 70% and 90% it predicts the same winning class and gets seven of ten labels right. Yet its losses are 0.610864 and 0.764528. A system deciding whether to retry a request needs to distinguish those two confidence estimates.

This lab traces the origin of 0.610864. Then it gives the model one extra input and measures how much the best attainable loss changes on this sample.

## 2. The concept

Imagine the service sends a stream of outcomes to a monitor. A common event needs little explanation. An event the monitor thought exceedingly unlikely is expensive to report. A code designed around the wrong frequencies spends extra space on average. Log loss has the same arithmetic.

| Quantity | What is being measured? | Request example |
|---|---|---|
| Surprise | Cost of one outcome | A failure when the predicted failure rate is 10% |
| Entropy | Mean surprise under the source's own probabilities | Best constant forecast for this sample |
| Cross-entropy | Mean surprise under the model's probabilities | Cost of forecasting 90% success for everyone |
| KL divergence | Extra cost from a distribution mismatch | Gap between that forecast and the best constant forecast |
| Mutual information | Average uncertainty removed by context | Reduction from knowing request size |

A bit is the information in one equally balanced binary choice. A nat uses the natural logarithm. These units scale the same quantity. For a known independent source, entropy in bits is a limit for average lossless coding cost over long blocks. Fractional bits need no fractional storage cells. A particular finite message can take more space because of boundaries, headers and coding overhead.

## 3. Under the hood

Use the same order everywhere, first success and then failure. Let **P** describe observed frequencies and **Q** the probabilities issued before seeing the label. Here P is an empirical estimate from ten observations. The future population can be different.

```mermaid
flowchart LR
    A[7 successes] --> B[Weight 0.7]
    C[3 failures] --> D[Weight 0.3]
    E[Model probabilities] --> F[Cost of success]
    E --> G[Cost of failure]
    B --> H[Weighted sum]
    F --> H
    D --> H
    G --> H
    H --> I[Cross-entropy]
    I --> J[Subtract entropy]
    J --> K[KL divergence]
```

The frequencies determine **how often** a cost counts. The forecast determines **how much** each occurrence costs. Swapping the arrays changes the question. Swapping only the class order silently scores the wrong event.

A single recorded label has a one-hot target such as `[1, 0]`. Its entropy is zero. Combining seven success labels and three failures into one group produces `[0.7, 0.3]`, whose entropy is positive. The model's shared prediction forces the same pair of costs on all ten observations.

## 4. Mathematics

### The price of one event

A logarithm answers a question about an exponent. Since $2^3=8$, $\log_2 8=3$. An event with chance $1/8$ singles out one of eight equally likely alternatives. Three binary decisions can identify it. We call its cost $s(p)$, where $p$ is the chance assigned to that event.

```math
s(p)=\log_b(1/p)=-\log_b p
```

The base $b$ is 2 for bits and $e\approx2.71828$ for nats. The minus sign makes the cost nonnegative. A certain event costs zero. Halving an event's probability adds one bit. For independent events with probabilities $a$ and $b'$, the joint probability is $ab'$. A logarithm turns that multiplication into addition, so $s(ab')=s(a)+s(b')$. For example, $1/2$ followed independently by $1/4$ gives $1/8$, or $1+2=3$ bits.

- At probability 0.001 the cost is $\log_2 1000=9.965784$ bits.
- One bit equals $\ln 2=0.693147$ nats. Divide nats by $\ln 2$ to get bits.
- An impossible event costs infinity if observed. An event with zero frequency contributes zero to its own expected cost. This uses the limit of $-p\ln p$ as $p$ approaches zero from above.

### Entropy, cross-entropy and likelihood

Let $K$ be the number of mutually exclusive outcomes. The index $i$ identifies one of them, $p_i$ is its observed share, $q_i$ its predicted probability and $\sum_i$ adds over the outcomes. Both distributions sum to one. $H$ denotes an average information cost.

```math
\begin{aligned}
H(P)&=\sum_i p_i s(p_i)=-\sum_i p_i\ln p_i\\
H(P,Q)&=\sum_i p_i s(q_i)=-\sum_i p_i\ln q_i
\end{aligned}
```

Write $q$ for the predicted success probability. The other probability is $1-q$. For $q=0.7$ the costs are $-\ln(0.7)=0.356675$ and $-\ln(0.3)=1.203973$. Weight them by their frequencies.

```math
\begin{aligned}
H(P)&=0.7(0.35667494)+0.3(1.20397280)\\
&\approx0.24967246+0.36119184\\
&\approx0.61086430\ \text{nats}=0.881291\ \text{bits}
\end{aligned}
```

At $q=0.9$ each success costs only 0.105361 nats, but each failure costs 2.302585 nats. The three failures alone contribute $0.3(2.302585)=0.690776$ to the mean. Add the successes' contribution of 0.073752 to get 0.764528.

Under the constant independent model, the likelihood of the **recorded sequence** is the product of seven factors $q$ and three factors $1-q$. Taking the negative logarithm and dividing by the ten observations gives the mean negative log-likelihood (NLL).

```math
\begin{aligned}
L(q)&=-\frac{1}{10}\ln\left(q^7(1-q)^3\right)\\
&=-\frac{7\ln q+3\ln(1-q)}{10}\\
&=-0.7\ln q-0.3\ln(1-q)=H(P,Q)
\end{aligned}
```

The logarithm is increasing. Maximizing this likelihood minimizes the mean NLL. For $0<q<1$, differentiate using the chain rule from [Lesson 05](../05-chain-rule-and-autodiff/README.md).

```math
L'(q)=-\frac{0.7}{q}+\frac{0.3}{1-q}
=\frac{-0.7(1-q)+0.3q}{q(1-q)}
=\frac{q-0.7}{q(1-q)}
```

The denominator is positive. The slope is negative below 0.7, zero at 0.7 and positive above it. This proves the minimum. At either endpoint the model gives an observed class zero probability and the loss diverges. With a sigmoid score $z$, multiply by $dq/dz=q(1-q)$ to recover the previous lab's gradient $q-0.7$.

### The extra cost and its direction

Subtract the best matching cost. The double bar in $D_{\mathrm{KL}}(P\|Q)$ separates the source on the left from the forecast on the right.

```math
\begin{aligned}
H(P,Q)-H(P)
&=\sum_{i:p_i>0}p_i(\ln p_i-\ln q_i)\\
&=\sum_{i:p_i>0}p_i\ln\frac{p_i}{q_i}=D_{\mathrm{KL}}(P\|Q)
\end{aligned}
```

At $q=0.5$, success contributes $0.7\ln(1.4)=0.235531$ and failure contributes $0.3\ln(0.6)=-0.153248$. Individual contributions can be negative. Their sum is 0.082283 nats. Adding that gap to the entropy gives 0.693147.

**Why the sum cannot be negative.** For positive $t$, the function $t-1-\ln t$ has derivative $1-1/t$. It decreases until $t=1$ and then increases. Its minimum is zero. Hence $-\ln t\geq1-t$. Set $t=q_i/p_i$ for each positive $p_i$ and multiply by $p_i$.

```math
D_{\mathrm{KL}}(P\|Q)\geq\sum_{i:p_i>0}(p_i-q_i)
=1-\sum_{i:p_i>0}q_i\geq0
```

Equality requires matching probabilities everywhere. If any $q_i=0$ where $p_i>0$, divergence is infinite. With fixed P and fixed inputs, minimizing cross-entropy minimizes this extra cost. The entropy term stays fixed.

For $A=(0.9,0.1)$ and $B=(0.5,0.5)$ the weights and ratios both change when the direction reverses.

```math
\begin{aligned}
D_{\mathrm{KL}}(A\|B)&=0.9\log_2(1.8)+0.1\log_2(0.2)=0.531004\ \text{bits}\\
D_{\mathrm{KL}}(B\|A)&=0.5\log_2(5/9)+0.5\log_2(5)=0.736966\ \text{bits}
\end{aligned}
```

The second calculation penalizes assigning 10% to something that happens half the time. This asymmetry rules out a distance metric.

For a uniform forecast $U$ with $K$ outcomes, every cost is $\log_2 K$ bits. Since $H(P,U)=H(P)+D_{\mathrm{KL}}(P\|U)$ in the same units, $H(P)\leq\log_2 K$. A fair binary source reaches one bit. A 99% / 1% source needs only 0.080793 bits on average. For 26 letters the maximum is 4.700440 bits. Counting the 221 ASCII letters in the [sample](examples/service.txt) gives 3.918497 bits per letter. This small empirical estimate ignores word order and cannot represent all English text.

### What changes when we observe the request size?

Call the input $X$ and the binary outcome $Y$. The request sizes are **synthetic**. They preserve the seven successes and three failures. Dividing each count by ten gives the joint probabilities $p(x,y)$ of the two events occurring together.

| Size X | Success | Failure | Row total | Success rate |
|---|---:|---:|---:|---:|
| Small | 5 | 1 | 6 | 5/6 |
| Large | 2 | 2 | 4 | 2/4 |
| Column total | 7 | 3 | 10 | 7/10 |

The marginal distributions are the row and column totals divided by ten, so $P_X=(0.6,0.4)$ and $P_Y=(0.7,0.3)$. Inside a row, divide by its own total. For example, $p(\text{success}\mid\text{small})=0.5/0.6=5/6$. The vertical bar means "given".

```math
\begin{aligned}
H(Y\mid X=\text{small})&=-\tfrac56\ln(\tfrac56)-\tfrac16\ln(\tfrac16)\\
&\approx 0.15193463+0.29862658=0.45056121\\
H(Y\mid X=\text{large})&=-2(0.5)\ln(0.5)\approx0.693147\\
H(Y\mid X)&=\sum_x p(x)H(Y\mid X=x)\\
&\approx0.6(0.45056121)+0.4(0.69314718)\\
&\approx0.27033673+0.27725887=0.54759560
\end{aligned}
```

Weighting by row size gives each request equal influence. The larger requests are individually harder to predict than before. The *average* uncertainty still drops.

**Joint entropy** is the average cost of reporting both size and outcome. Since $p(x,y)=p(x)p(y\mid x)$, the joint cost splits into two log terms. Averaging the first over all outcomes leaves the size entropy. Averaging the second gives the conditional entropy. This is the entropy chain rule.

```math
\begin{aligned}
H(X,Y)&=-\sum_{x,y}p(x,y)\ln p(x,y)\\
&=H(X)+H(Y\mid X)\\
&\approx0.67301167+0.54759560=1.22060727
\end{aligned}
```

**Mutual information (MI)** compares the joint distribution with what independence would predict. Under independence the four cells would be $(0.42,0.18,0.28,0.12)$. The observed cells are $(0.5,0.1,0.2,0.2)$ in row order. In the ratio below the factor $p(x)$ cancels, leaving $p(y\mid x)/p(y)$. Splitting the logarithm yields the reduction in uncertainty.

```math
\begin{aligned}
I(X;Y)&=D_{\mathrm{KL}}(P_{XY}\|P_XP_Y)\\
&=\sum_{x,y}p(x,y)\ln\frac{p(x,y)}{p(x)p(y)}\\
&=H(Y)-H(Y\mid X)\\
&\approx0.61086430-0.54759560=0.06326870
\end{aligned}
```

MI is symmetric because exchanging the variables just transposes both tables. It is zero for independence. If X perfectly determines Y, the conditional entropy vanishes. A model using one probability per size reaches the conditional entropy here because it uses the exact observed row frequencies. A different model pays an additional average conditional KL cost.

The detailed run ranks three candidate inputs by empirical MI. Size scores 0.063269, route scores 0.024157 and a constant scores zero nats. This ranking misses interactions. In the [balanced XOR example](../05-chain-rule-and-autodiff/README.md), either input alone has zero MI with the label, while the pair determines it and carries one bit. Dependence can be nonlinear, and a measured association alone cannot establish cause.

### From raw scores to a classification loss

Let $z_i$ be a raw class score, called a logit. Softmax makes each weight positive with $e^{z_i}$ and divides by the sum over all classes $j$. For correct class $y$, the one-hot target puts weight one at $y$ and zero elsewhere. Only one cross-entropy term survives.

```math
q_i=\frac{e^{z_i}}{\sum_j e^{z_j}},
\qquad L=-\ln q_y=\ln\left(\sum_j e^{z_j}\right)-z_y
```

Take logits `[5, 2, 0.5]` and correct index 1, the **second** class. Subtract the maximum 5 from every score. This divides every weight by the same positive number $e^5$, leaving the probabilities unchanged.

| Operation | Result |
|---|---|
| Shift | `[0, -3, -4.5]` |
| Exponentiate | `[1, 0.04978707, 0.01110900]` |
| Sum | `1.06089606` |
| Correct probability | `0.04978707 / 1.06089606 = 0.046929` |
| Loss | `ln(1.06089606) - (-3) = 3.059114` nats |

A one-hot target has zero loss when its class receives probability one. With at least two classes and finite logits, all softmax weights are positive in exact arithmetic. The limit is approached as the correct score pulls arbitrarily far ahead.

For a general normalized target, insert $\ln q_i=z_i-\ln\sum_j e^{z_j}$ into the weighted loss. The log sum has total weight one. Differentiate with respect to one score $z_k$. The derivative of the sum inside the log is $e^{z_k}$ because every other score is constant.

```math
\begin{aligned}
L&=\ln\left(\sum_j e^{z_j}\right)-\sum_i p_i z_i\\
\frac{\partial L}{\partial z_k}&=\frac{e^{z_k}}{\sum_j e^{z_j}}-p_k=q_k-p_k
\end{aligned}
```

Here the gradient is `[0.942599, -0.953071, 0.010471]`. Gradient descent subtracts a positive multiple of it, increasing the second score and decreasing the others. The components sum to zero before rounding, consistent with the common shift having no effect.

**Label smoothing** mixes the one-hot target with a uniform distribution. For mixing fraction $\varepsilon$ between zero and one, use $p_i'=(1-\varepsilon)p_i+\varepsilon/K$. With four classes and $\varepsilon=0.1$, give each class $0.1/4=0.025$, then add 0.9 at index 2. The target becomes `[0.025, 0.025, 0.925, 0.025]`. The gradient becomes $q-p'$. Even a very confident correct prediction can now receive a signal to reduce its score. This changes training targets. The [previous count smoothing](../07-bayes-theorem/README.md) changed estimated word frequencies.

### From token loss to perplexity

Let $N$ be the number of scored tokens, $t$ the position and $q_t$ the probability assigned to the actual token given its preceding context. Multiply those conditional probabilities to get the sequence probability. The $N$th root gives the geometric mean. Perplexity (PPL) is its reciprocal.

```math
\mathrm{PPL}=\left(\prod_{t=1}^{N}q_t\right)^{-1/N}
=\exp\left(-\frac{1}{N}\sum_{t=1}^{N}\ln q_t\right)
=2^{\text{mean loss in bits}}
```

The two rows in `TOKENS` put probabilities 3/4 and 1/2 on their respective correct tokens. The first has weights `[3, 1]` and the second has weights `[1, 1]`.

1. Multiply the probabilities to get $0.75\times0.5=0.375$.
2. Mean NLL is $-\ln(0.375)/2=0.490415$ nats.
3. Exponentiate once to get $1/\sqrt{0.375}=1.632993$.

Uniform predictions over 50 tokens give exactly 50. A poor forecast can exceed the vocabulary size. The result describes an equivalent uniform choice count. It does not count the model's literal options.

## 5. Visualization

![Mean cross-entropy against predicted success probability, with the entropy minimum at 70 percent and the excess cost at 90 percent](outputs/loss-curve.svg)

Move horizontally to change the model's prediction while keeping the observations fixed. The dashed line stays fixed. The vertical gap measures KL divergence. The chart shows a portion of the probability axis because the loss grows without bound near either end. [figure.py](figure.py) computes every point directly from the scoring function.

## 6. Build from scratch

The [main program](main.py) runs entirely with the standard library. The computation starts from probabilities, counts or scores.

1. For probabilities, [information.py](information.py) validates the inputs and computes one cost per observed class. A weighted sum gives the expected cost. Subtracting the two event costs before averaging gives an independent calculation of KL.
2. For counts, `analyze_counts` normalizes a rectangular table. It computes row entropies and the KL between the observed table and the product of its margins independently. The tests can therefore check both the chain rule and the MI identity.
3. For scores, [classification.py](classification.py) computes log probabilities directly. It scores hard or soft targets and returns both the loss and its analytic gradient. Token scoring selects one log probability per row and averages before exponentiation.

## 7. Code explanation

```python
validate(p)
validate(q)
return math.fsum(pi * surprise(qi) for pi, qi in zip(p, q, strict=True) if pi > 0)
```

- `validate` checks each probability and allows an absolute mass error of at most `1e-12`. No probabilities are silently rescaled.
- `zip(..., strict=True)` pairs the same class in both vectors and rejects mismatched lengths. A plain Python `zip` would stop at the shorter input. A Java loop over two arrays should check both lengths explicitly.
- `if pi > 0` runs before the product. It prevents the undefined operation `0 * infinity`. A positive weight on zero predicted mass still yields infinity.
- The generator streams contributions into `math.fsum` to reduce summation error. Java `double` and Python `float` both have finite precision. A tiny computed KL near zero can have either sign from rounding. Compare with a tolerance.
- `target` rejects negative labels explicitly. Python's index `-1` would select the last class. Java array indexing would throw an exception.

A probability can round to zero even though its logarithm is representable. With scores `[1000, -1000]`, shifting gives `[0, -2000]`. Exponentiating the second value in a floating-point calculation gives zero. Taking its log next would fail. The implementation instead calculates each shifted score minus the log normalizer. The correct log probability for class 1 stays near −2000 and the loss is 2000.

The maximum contributes exactly one to the shifted sum. `math.log1p(tail)` computes the log of one plus the remaining mass accurately even if `1 + tail` would round to one. Only one maximum is excluded, preserving ties. Java provides `Math.log1p`. Perplexity itself may overflow even when mean NLL is finite, so the program returns infinity for that exponentiation and keeps the log loss available.

| Operation | Time | Auxiliary space |
|---|---:|---:|
| Entropy, cross-entropy or KL over K classes | O(K) | O(1) for fixed precision |
| One log-softmax and gradient | O(K) | O(K) |
| R by C count table | O(RC) | O(RC) for the two flattened distributions |
| N predictions over K tokens | O(NK) | O(K) beyond the given inputs |

## 8. Execution

Run from the learning project root in PowerShell. The `-S` option removes the normal site-package setup, so the detailed example and test run also check the standard-library path.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\09-information-theory'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -X utf8 "$lab\figure.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
```

The main run printed the following results. Values are rounded separately.

```text
Ten requests | 7 successes, 3 failures
H(P) = 0.610864 nats = 0.881291 bits
q(success)    CE nats    KL nats
      0.50   0.693147   0.082283
      0.70   0.610864   0.000000
      0.90   0.764528   0.153664

Synthetic request size | success, failure
Small: (5, 1)  q(success) = 0.833333
Large: (2, 2)  q(success) = 0.500000
H(Y|X) = 0.547596 nats
I(X;Y) = 0.063269 nats per request

Three classes | correct index 1
Probabilities = (0.942599, 0.046929, 0.010471)
Loss = 3.059114 nats
Gradient = (0.942599, -0.953071, 0.010471)
Extreme scores: loss = 2000.000000 nats
Two tokens: mean NLL = 0.490415, PPL = 1.632993
```

The 0.082283 nats at 50% can be removed by changing a single constant. The additional 0.063269 nats require distinguishing the groups in this experiment. This is an in-sample calculation. It gives no guarantee for future requests.

The detailed run also printed the following three-class comparison and smoothing sweep. Both forecasts in the comparison use the same data distribution, `[0.7, 0.2, 0.1]`. The smoothing sweep keeps the scores `[1, 0.5, 3, 0.2]` fixed.

```text
Model comparison in bits
(0.6, 0.25, 0.15): H=1.156780  KL=0.032793  CE=1.189572
(0.1, 0.1, 0.8): H=1.156780  KL=1.865148  CE=3.021928
KL(A||B) = 0.531004, KL(B||A) = 0.736966

Joint and conditional entropy in nats
H(X,Y) = 1.220607, H(X) = 0.673012, H(Y|X) = 0.547596
    size: 0.063269 nats
   route: 0.024157 nats
constant: 0.000000 nats

Label smoothing | target entropy and loss in nats
eps=0.00  H=0.000000  CE=0.245477
eps=0.05  H=0.201114  CE=0.336727
eps=0.10  H=0.348780  CE=0.427977
eps=0.20  H=0.587501  CE=0.610477

Token scoring
Mean CE = 0.490415, mean NLL = 0.490415
Uniform over 50 tokens: PPL = 50.000000
```

All 39 [distribution and context](tests/test_information.py) and [classification and token](tests/test_classification.py) tests passed with and without site packages. They include a direct likelihood calculation, a sweep of 101 predictions, independent entropy identities, a central-difference gradient check, impossible events, repeated scores, empty rows, mismatched shapes and an overflow case.

## 9. Production approach

Only [compare.py](compare.py) uses the packages in [requirements.txt](requirements.txt). Run the installation command if these dependencies are missing.

```powershell
& $python -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\compare.py"
```

The CPU run used 64-bit floating point and printed the following.

```text
SciPy and PyTorch: 5 distribution pairs and the grouped loss agree.
PyTorch CPU float64: 7 losses and gradients, max absolute error = 1.11e-16
Token perplexity from PyTorch NLL = 1.632993
```

- [SciPy entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) accepts weights and normalizes them. Validate at the service boundary if a malformed probability vector should fail.
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) accepts logits. Use a class index or a correctly normalized target with the same class order. Passing probabilities as logits changes the forecast being scored. The comparison checks the gradient through automatic differentiation.
- For [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html), the default target representation is probabilities. To compute $D_{\mathrm{KL}}(P\|Q)$ supply `log Q` first, then `P`. Use `reduction="sum"` for a single vector and `"batchmean"` for a batch shaped `[batch, classes]`. Averaging over every class as well can change the scale.
- A Java backend can store the model version, class order, score convention, event count and **sum** of negative log probabilities per interval. Divide the combined sum by the combined count. Averaging worker means would give equal influence to workers with unequal traffic. Record impossible events separately.
- Fit frequencies on training data and score on held-out requests. A request ID can appear perfectly informative when each ID is unique. Exclude fields created after prediction. Tune smoothing on separate validation data and evaluate hard-label NLL and calibration consistently.

## 10. Real-world applications

- **Service reliability.** Compare a shared probability with forecasts conditioned on request metadata available at decision time. Check cost by subgroup because the overall mean can hide a worse result for one group.
- **Classification.** Accuracy keeps only the winning class. Log loss distinguishes 70% from 90% confidence. Evaluate the decision threshold and calibration separately.
- **Feature selection.** Use MI to screen discrete features, then check stability, redundant inputs and interactions. Small samples and many unique categories can inflate empirical MI.
- **Language model evaluation.** Combine token log losses across the same evaluation text, tokenizer, context rules and padding mask. Exponentiate the global token average once. This lab only scores synthetic tokens.

### References and scope

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/information-theory), [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/09-information-theory/docs/en.md), [Python example](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/09-information-theory/code/information_theory.py) and [TypeScript example](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/09-information-theory/code/information_theory.ts) cover the same core measures. The reference Python classifier takes a logarithm after softmax. The TypeScript classifier uses log-sum-exp. The lab keeps the entire subtraction in shifted coordinates and tests the edge cases. The course's feature and sequence demos use generated random samples. This lab uses fixed tables and tokens for reproducible hand calculations. No training of a language model, GPU comparison or live deployment was performed.

[Previous · Optimization — Gradient Descent Family](../08-optimization/README.md) · [Next · Dimensionality Reduction — PCA, t-SNE, UMAP](../10-dimensionality-reduction/README.md)
