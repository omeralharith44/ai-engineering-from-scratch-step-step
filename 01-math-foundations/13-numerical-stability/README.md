# 13 · Numerical Stability

[Curriculum](../../ROADMAP.md#phase-01) · [Run the experiments](main.py) · [Numerical debugging guide](outputs/prompt-numerical-debugger.md)

## 1. The problem

The [tensor lab](../12-tensor-operations/README.md) normalized one row of attention scores at a time. A common offset should leave the probabilities unchanged. Consider three scores, (0, 1, 2). The last score leads the second by one and the first by two. Adding 100 to every entry preserves both margins. Subtracting 105 also preserves them.

A direct float32 computation can turn the first shift into three NaNs and the second into a confident prediction of (0, 0, 1). The latter passes checks for finite values, range and sum. A useful extra test checks whether the answer respects a known mathematical invariant.

This lab investigates where the information disappears. The relevant stages are input conversion, intermediate arithmetic, accumulation, and output storage.

## 2. The concept

A machine can represent only a discrete set of values in a fixed number of bits. Each operation may round to a nearby representable number. A stable algorithm limits how much those small errors affect the final result. The conditioning of a problem describes how sensitive its exact answer is to changes in the input. Even a good algorithm cannot recover differences already erased by an input cast.

### Reading the bits

For a normal binary number, let $s$ be the sign bit, $E$ the stored exponent, $b$ the exponent bias, $F$ the integer encoded by the fraction bits and $p$ the number of those bits. Then

```math
x=(-1)^s\left(1+\frac{F}{2^p}\right)2^{E-b}.
```

The leading one is implicit. For example, $5.75=4+1+1/2+1/4=101.11_2=1.0111_2\times2^2$. Its sign is positive, its unbiased exponent is 2 and its fraction is $1/4+1/8+1/16=0.4375$. Multiplying $1.4375$ by 4 recovers 5.75. In binary32 the bias is 127, so the exponent field stores 129.

| Format | Sign | Exponent | Stored fraction | Gap above 1 | Largest finite value |
|---|---:|---:|---:|---:|---:|
| float16 | 1 | 5 | 10 | $2^{-10}$ | 65,504 |
| bfloat16 | 1 | 8 | 7 | $2^{-7}$ | approximately $3.39\times10^{38}$ |
| float32 | 1 | 8 | 23 | $2^{-23}$ | approximately $3.40\times10^{38}$ |
| float64 | 1 | 11 | 52 | $2^{-52}$ | approximately $1.80\times10^{308}$ |

Exponent bits govern range. Fraction bits govern local precision. A wider range and finer precision are separate properties. At 100,000 the half-precision conversion overflows. The bfloat16 conversion gives 99,840. Near one, float16 represents much smaller differences than bfloat16.

An all-zero exponent encodes zero or a subnormal value. A subnormal has no implicit leading one. It allows progressively smaller magnitudes with fewer useful significant bits. For float16 the smallest positive normal is $2^{-14}$ and the smallest positive subnormal is $2^{-24}$. Under round-to-nearest with ties to even, the midpoint $2^{-25}$ rounds to zero. A value just above that midpoint can round up to $2^{-24}$. Some hardware modes flush subnormals to zero.

An all-ones exponent with a zero fraction represents infinity. With a nonzero fraction it represents NaN. A large positive exponential can overflow to infinity. Dividing two infinities, or dividing zero by zero, produces NaN under ordinary NumPy array semantics. Python scalar APIs can raise exceptions for the same operations.

## 3. Under the hood

### Rounding near one

The machine epsilon reported by [NumPy finfo](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html) is the distance from 1 to the next larger number of the format. With float32, the next value is $1+2^{-23}$. Adding exactly $2^{-24}$ lands halfway, so rounding to even chooses 1. The first lost step during repeated halving is half of epsilon. Many smaller increments also disappear.

Spacing grows with magnitude. In $[2^e,2^{e+1})$ the spacing for normal binary numbers is $2^{e-p}$. At $2^{24}$ a float32 step is 2. At $10^8$ the exponent is 26 and the step is $2^{26-23}=8$. At roughly $10^{12}$ the step is $2^{39-23}=65,536$.

### Rounding in decimal-looking expressions

Decimal 0.1 equals $1/10$. A finite binary fraction has a power of two as its reduced denominator. The factor 5 in 10 prevents an exact representation. The [Python floating-point tutorial](https://docs.python.org/3/tutorial/floatingpoint.html) explains how a short printed decimal can conceal this approximation. Python's ordinary float on the tested system is binary64.

Addition order matters. With $a=10^{16}$, $b=-10^{16}$ and $c=1$, evaluating $(a+b)+c$ gives 1. Evaluating $a+(b+c)$ gives 0 because the addition inside the parentheses loses the unit first. Parallel reductions can use different addition orders.

For approximate comparisons between finite numbers $a$ and $b$, the lab uses the criterion from `math.isclose`,

```math
|a-b|\le\max\left(t_{\rm abs},t_{\rm rel}\max(|a|,|b|)\right).
```

The absolute tolerance protects comparisons near zero. The relative tolerance scales with magnitude. Choose both from the dtype, units and acceptable error. Exact comparisons are intentional when inspecting stored bits, counting exact zeros or checking discrete labels.

### Where a finite answer can go wrong

| Failure | Mechanism | Diagnostic |
|---|---|---|
| Overflow | Magnitude exceeds the usable range | Inspect each exponential and reduction before division |
| Underflow | A tiny result loses precision or rounds to zero | Count unexpected zeros and compare with a wider computation |
| Cancellation | Two close approximations lose their shared leading digits on subtraction | Compare the size of each operand to the desired difference |
| Accumulation | Repeated rounding suppresses small increments | Change order or compare with a compensated or wider sum |
| Invalid operation | Examples include zero divided by zero and infinity minus infinity | Stop at the first invalid operation and inspect its inputs |

For example, rounding 1.0000001 to float32 and subtracting 1 yields $1.1920928955\times10^{-7}$. The intended difference is $10^{-7}$. The relative error is about 19.21%. Here the stored inputs already carry the error. The subtraction exposes it.

## 4. Mathematics

### A stable probability row

For one row of finite scores $z=(z_1,\ldots,z_K)$, softmax assigns probability $p_i$ to class $i$. Let $m=\max_j z_j$ and $s_i=z_i-m$.

```math
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
   =\frac{e^{z_i}e^{-m}}{\sum_j e^{z_j}e^{-m}}
   =\frac{e^{s_i}}{\sum_j e^{s_j}}.
```

The multiplication by $e^{-m}$ is algebraic. Compute the differences before taking exponentials. Every $s_i$ is at most zero and at least one is zero. Each exponential is at most one, and the denominator contains at least one unit. A sufficiently wide accumulator is still needed for very long rows. Small individual probabilities may still round to zero.

For $z=(100,101,102)$, $m=102$. The shifted scores are $(-2,-1,0)$. The exponentials are approximately $(0.135335,0.367879,1)$. Their sum is $1.503214$. Dividing each numerator by this sum gives $(0.090031,0.244728,0.665241)$.

### Log-sum-exp and categorical cross-entropy

Taking the logarithm of a sum of exponentials gives

```math
\operatorname{LSE}(z)
=\log\left(e^m\sum_j e^{z_j-m}\right)
=m+\log\left(\sum_j e^{s_j}\right).
```

Let $j^*$ be one maximizing index. Its exponential is one. Keep all other terms in a tail $t=\sum_{j\ne j^*} e^{s_j}$. Then $c=\log(1+t)$, computed by `math.log1p(t)`, is the shifted log normalizer. Exclude just one winner so ties still count. Three equal scores of $-1000$ give $-1000+\log 3=-998.901387711$.

For the correct class $y$, the loss is the negative log probability. In natural-log units,

```math
\log p_i=s_i-c,\qquad
L=-\log p_y=c-s_y.
```

For $(1000,-1000)$ and $y=1$ with zero-based class indices, $s_y=-2000$. The rare probability rounds to zero, yet its log probability is representable as $-2000$ and its loss is 2000. Computing `-log(softmax(z)[y])` loses that answer.

A second trap appears for two scores of $10^{16}$. Each probability is one half. Adding $\log 2$ to $10^{16}$ in binary64 rounds back to $10^{16}$. Computing `logsumexp(z) - z[y]` then gives zero. Keeping $c$ separate gives $\log 2-0=0.693147181$. The formula also preserves the tiny positive loss of the winning class in (50, 0, 0).

### Binary scores

For the sigmoid $\sigma(x)=1/(1+e^{-x})$, multiply numerator and denominator by $e^x$ on the negative branch. The two safe branches use $t=e^{-|x|}$.

```math
\sigma(x)=
\begin{cases}
1/(1+t)&x\ge 0\\
t/(1+t)&x<0
\end{cases}
```

For binary label $y$ define $u=x$ when $y=0$ and $u=-x$ when $y=1$. The binary cross-entropy is $\log(1+e^u)$. Factor out $e^u$ when $u$ is positive to obtain

```math
L=\max(u,0)+\log(1+e^{-|u|}).
```

At $x=-1000$ and $y=1$ this gives 1000 even when the stored sigmoid is zero. Adding a constant to a probability before the logarithm changes the objective and can cap the loss of a confidently wrong prediction.

### Population variance without large raw moments

For $n$ readings $x_i$ with mean $\mu$, population variance is the average squared deviation. Expanding the square gives the equivalent raw-moment formula

```math
v=\frac1n\sum_i(x_i-\mu)^2
 =\frac1n\sum_i x_i^2-2\mu\frac1n\sum_i x_i+\mu^2
 =\frac1n\sum_i x_i^2-\mu^2.
```

For 1,000,000, 1,000,001 and 1,000,002 the mean is 1,000,001 and the deviations are $-1,0,1$. Thus $v=(1+0+1)/3=2/3$. In the tested float32 accumulation order the two raw terms round to 1,000,001,961,984 and 1,000,002,027,520. Their difference is $-65,536$.

Welford's online update stores the count $n$, running mean $\mu_n$ and sum of squared deviations $M_{2,n}$. With all state initially zero and $x_n$ the incoming reading,

```math
\delta=x_n-\mu_{n-1},\qquad
\mu_n=\mu_{n-1}+\delta/n,\qquad
M_{2,n}=M_{2,n-1}+\delta(x_n-\mu_n).
```

The mean moves by one share of the gap. The old deviations sum to zero, so the old readings contribute an additional $(n-1)(\delta/n)^2$ after that shift. The new reading contributes $((n-1)\delta/n)^2$. Adding them gives $\delta^2(n-1)/n=\delta(x_n-\mu_n)$.

| Reading | Updated mean | Added squared deviation | Running M2 |
|---:|---:|---:|---:|
| 1,000,000 | 1,000,000 | 0 | 0 |
| 1,000,001 | 1,000,000.5 | 1 × 0.5 | 0.5 |
| 1,000,002 | 1,000,001 | 1.5 × 1 | 2 |

Divide $M_2$ by $n$ for this population calculation. The sample estimator would divide by $n-1$ for $n>1$. At an offset of 100,000,000, all three readings round to the same float32 value before the update. Retain the original precision or subtract a known baseline while the original data still distinguish the readings.

### Check a gradient with centered differences

For a smooth scalar function $f$, estimate the slope at $x$ with a positive step $h$. The forward estimate uses $(f(x+h)-f(x))/h$. The centered estimate is

```math
D_h=\frac{f(x+h)-f(x-h)}{2h}.
```

In the Taylor expansions about $x$, the constant and even-power terms cancel in the numerator. The leading terms are $2hf'(x)+h^3f'''(x)/3$. Dividing by $2h$ gives a leading truncation error $h^2 f'''(x)/6$. Rounding in function values is amplified by division by $h$. Reducing the step eventually makes the estimate worse.

For $f(x)=x^2$, $x=3$ and $h=0.1$, the centered estimate is $(9.61-8.41)/0.2=6$. We use $e^x$ at $x=1$ for the step study because its third derivative is nonzero and its exact slope is $e$.

### Check a 3 by 2 affine transformation

Use a three-row matrix $W$, a two-entry input $x$, three biases $b$ and three targets $y$. Let $r=Wx+b-y$ denote prediction minus target and $L=\frac12\sum_i r_i^2$. Here the factor one half cancels the two from differentiation.

```math
W=\begin{bmatrix}1&-1\\0.5&2\\-1&0.25\end{bmatrix},
\quad x=\begin{bmatrix}2\\-1\end{bmatrix},
\quad b=\begin{bmatrix}0\\1\\-0.5\end{bmatrix},
\quad y=\begin{bmatrix}1\\0\\-1\end{bmatrix}.
```

The three predictions are $2+1+0=3$, $1-2+1=0$ and $-2-0.25-0.5=-2.75$. The residuals are $(2,0,-1.75)$. The loss is $(4+0+3.0625)/2=3.53125$.

A change in $W_{ij}$ changes only residual $i$, at rate $x_j$. A bias changes that residual at rate one. An input affects every residual. Applying the chain rule gives

```math
\frac{\partial L}{\partial W_{ij}}=r_ix_j,\qquad
\frac{\partial L}{\partial b_i}=r_i,\qquad
\frac{\partial L}{\partial x_j}=\sum_i W_{ij}r_i.
```

The first weight gradient is $2\times2=4$. The input derivatives are $1(2)+0.5(0)-1(-1.75)=3.75$ and $-1(2)+2(0)+0.25(-1.75)=-2.4375$. Check all six weights, three biases and two input entries independently. This is a derivative verification example only.

## 5. Visualization

Each point uses the same objective. Moving right reduces the step by a factor of ten each time. The displayed error is absolute, so lower is better.

![The centered estimate improves and then loses accuracy as its step shrinks](outputs/gradient-check.png)

The low-error region depends on the function, parameter scale and working precision. Repeat a check at several steps. Avoid nondifferentiable points and hold randomness fixed.

## 6. Build from scratch

The [core demonstration](main.py) runs without third-party packages. The following examples use the lesson directory on the Python import path.

```python
import math

from gradients import POINT, backward, centered, mismatches, objective
from precision import fp32, variance
from stable import cross_entropy, softmax

assert softmax((100, 101, 102)) == softmax((0, 1, 2))
assert math.isclose(cross_entropy((1e16, 1e16), 1), math.log(2))
assert cross_entropy((1000, -1000), 1) == 2000

raw, online = variance([1000000, 1000001, 1000002], fp32)
assert raw < 0 and math.isclose(online, 2 / 3, rel_tol=1e-6)

estimate = centered(objective, POINT, 1e-5)
assert mismatches(backward(POINT), estimate) == ()
```

1. [precision.py](precision.py) uses `struct` to round a Python value to IEEE binary16 or binary32 and unpack it for inspection. The bfloat16 conversion starts from binary32. It rounds the upper half upward when the discarded part exceeds half a unit, or equals half with an odd retained bit. The exercise uses native Python operations between explicitly chosen rounding points.
2. [stable.py](stable.py) computes a shared shift and log correction. Probability, log probability and categorical loss have separate output paths. It also implements sigmoid, binary loss, clipping, row normalization and a guard that identifies the first non-finite entry.
3. [gradients.py](gradients.py) computes the analytical gradient, then perturbs each coordinate independently. The objective recomputes the prediction from the candidate parameters. The checker returns every mismatched position and rejects invalid values or a step lost entirely to rounding.

## 7. Code explanation

### Summation and variance

The plain accumulator rounds every addition. The compensated variant keeps a correction $c$. For each input $x$ and running total $t$, compute $y=x-c$, $u=t+y$, $c=(u-t)-y$ and finally $t=u$. The next iteration accounts for the part of the last addition that rounding lost. This is Kahan summation. For small standard-library reductions, `math.fsum` is also useful. Compensation cannot restore values that disappeared before the sum began.

The raw and online variance implementations take the same input stream and round each named arithmetic operation to the selected format. These are small diagnostic examples. A production alternative uses a wider accumulator and a two-pass computation over centered values. Reordering arithmetic can change the precise numerical failure.

### Scaling, clipping and normalization

A constant positive loss scale $S$ gives $\nabla(SL)=S\nabla L$. The teaching simulation stores the scaled gradient in half precision and divides by $S$ in wider arithmetic. It cannot repair a value already rounded to zero. The [comparison](compare.py) also runs real CPU differentiation through a cast to half precision and back. The scalar loss multiplies that result by $10^{-8}$. Its small derivative must cross the half-precision boundary during the backward pass.

The simplified scale controller checks the whole vector. If any scaled entry overflows, it skips the update, halves the scale and resets the success count. After two consecutive successes it doubles the scale for the next step. The interval is deliberately short to demonstrate both directions. The controller rejects invalid source gradients instead of treating a broken objective as a range problem.

For a finite vector $g$ and threshold $T>0$, value clipping limits each coordinate separately. Norm clipping returns $g$ when its length is at most $T$, otherwise it returns $Tg/\lVert g\rVert_2$. For $g=(3,4)$ and $T=2$, the length is $\sqrt{9+16}=5$. Multiplying both entries by $2/5$ gives $(1.2,1.6)$, preserving direction. Value clipping gives $(2,2)$, with length $\sqrt8$. The implementation divides by the largest magnitude before finding the length so it can handle very large finite coordinates.

For one feature row, scalar gain $\gamma$, bias $\beta$, population variance $v$ and positive stabilization term $\epsilon$,

```math
y_i=\gamma\frac{x_i-\mu}{\sqrt{v+\epsilon}}+\beta.
```

For three identical values of 5, the mean is 5 and variance is 0. A positive $\epsilon$ keeps the denominator positive. The output equals the bias. This parameter has the units of variance. It serves a different purpose from machine epsilon. The implementation computes the mean and spread in scaled units to avoid squaring very large values. Batch normalization, layer normalization and RMS normalization use different axes or centering choices. Only one row of layer normalization with shared gain and bias is implemented here.

### Engineering choices

A Java `float` uses binary32 and a Java `double` uses binary64. A Python `float` in this runtime is binary64. Converting an array of Java doubles to float32 at a service boundary can erase small differences between large values. Check the original and converted samples separately. For event times, one option is to subtract a shared origin while the values are still integer ticks, then send the smaller offsets with declared units. Floating-point Java arithmetic can return non-finite values where Python scalar arithmetic raises an exception. Validate finite inputs and outputs in either runtime.

The lab accepts nonempty finite vectors and integer class indices. It reports non-finite log probabilities or a loss outside the output range. It has no convention for masked rows with intentional negative infinity. Handle masks and all-masked rows explicitly before applying this contract.

| Work | Time | Extra storage |
|---|---|---|
| Accumulate or estimate variance over $n$ readings | $O(n)$ | $O(1)$ streaming state |
| Softmax or log loss over $K$ classes | $O(K)$ | $O(K)$ in this implementation |
| Clip or normalize $d$ entries | $O(d)$ | $O(d)$ including result and temporary vectors |
| Centered check of $P$ parameters | $2P$ objective evaluations plus $O(P^2)$ tuple copying | $O(P)$ beyond the objective |
| Dense affine map with $m$ outputs and $n$ inputs | $O(mn)$ per forward or analytical backward pass | $O(mn)$ for the weight gradient |

## 8. Execution

Run from the learning project root in Windows PowerShell. The `-S` run excludes site packages. The standard-library suite covers [format boundaries](tests/test_precision.py), [losses and safeguards](tests/test_stable.py) and [derivatives](tests/test_gradients.py).

```powershell
$lab = '.\01-math-foundations\13-numerical-stability'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
```

Observed output from the application follows. Direct float32 exponentials in this demonstration are computed with `math.exp` and rounded to float32 for these specific scores. The library experiment below also performs direct array operations in float32.

```text
Format     gap above 1    lost half-step    1e-8          100000
float16    9.76562e-04     4.88281e-04    0.00000e+00   inf
bfloat16   7.81250e-03     3.90625e-03    1.00117e-08   99840
float32    1.19209e-07     5.96046e-08    1.00000e-08   100000
float64    2.22045e-16     1.11022e-16    1.00000e-08   100000
0.1 + 0.2: 0.30000000000000004
float32 consecutive integers: 16777216.0 16777216.0
Rounded difference: 1.1920928955e-07
Sum of 100000 small terms: plain=0.0099946940  compensated=0.0099999998  exact=0.01
Variance at 1000000: float32 inputs=(1000000.0, 1000001.0, 1000002.0)  raw=-65536  online=0.66666669
Variance at 100000000: float32 inputs=(100000000.0, 100000000.0, 100000000.0)  raw=0  online=0.00000000
Scores (0, 1, 2): direct float32=finite  stable=(0.090031, 0.244728, 0.665241)
Scores (100, 101, 102): direct float32=exp[0] is inf.  stable=(0.090031, 0.244728, 0.665241)
Scores (-120, -119, -118): direct float32=zero denominator  stable=(0.090031, 0.244728, 0.665241)
Log-sum-exp of three -1000 scores: -998.901387711
Extreme pair: p[1]=0.0  log p[1]=-2000.0  loss=2000.0
Equal scores: subtract later=0.0  shifted loss=0.693147181
Binary: sigmoid(-1000)=0.0  loss for label 1=1000.0
Linear map: residuals=(2.0, 0.0, -1.75)  half squared error=3.53125
Analytic gradient: (4.0, -2.0, 0.0, -0.0, -3.5, 1.75, 2.0, 0.0, -1.75, 3.75, -2.4375)
Checked 11 entries. Max gap=4.513e-11
Injected error detected at: (0,)
Step       forward error   centered error
1e-01      1.406e-01       4.533e-03
1e-03      1.360e-03       4.530e-07
1e-05      1.359e-05       5.859e-11
1e-07      1.399e-07       5.859e-11
1e-09      2.154e-07       6.603e-09
1e-11      3.263e-05       1.043e-05
1e-13      4.559e-04       4.559e-04
1e-15      3.903e-01       1.683e-01
FP16 scale=1: zeros=2430/10000 (24.30%)
FP16 scale=1024: zeros=0/10000 (0.00%)
Gradient 80: skip, scale 1024 -> 512
Gradient 80: accept, scale 512 -> 512
Gradient 1e-08: accept, scale 512 -> 1024
Clip by value: (2.0, 2.0)  length=2.828427
Clip by norm: (1.2, 1.6)  length=2.000000
Constant normalized row: (0.0, 0.0, 0.0)
Peak after ten transforms: raw=10172.459375  normalized=1.999998
```

All 50 tests passed both ways. The injected defect changes the first analytical weight derivative by one. Detection at position 0 is the expected result. The ten repeated transformations use the same input and the same map $x\mapsto\max(0,2.5x+0.1)$. Normalizing after each map limits the observed peak in this example. It cannot guarantee stable training in general.

## 9. Production approach

The [comparison](compare.py) and [figures](figures.py) use the [optional packages](requirements.txt) already available in the project environment.

```powershell
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

```text
Four format gaps and 52 stored values agree.
Offset 1000000: exact input variance=0.666667  variance after cast=0.666667
Offset 100000000: exact input variance=0.666667  variance after cast=0.000000
All 20000 FP16 storage results match NumPy.
Seven rows: max absolute loss gap=5.551e-17
Offset -105: finite direct=[0.0, 0.0, 1.0]  shifted winner=0.665241
Offset 100: raw exp=[inf, inf, inf]  direct softmax=[nan, nan, nan]
Offset -120: raw exp=[0.0, 0.0, 0.0]  direct softmax=[nan, nan, nan]
float32 probability loss at [1000, -1000]: inf
Direct loss from logits: 2000
Affine map: 11 derivatives agree with autograd. Gradcheck passed.
CPU backward through FP16, scale=1: restored gradient=0.000000000e+00
CPU backward through FP16, scale=1024: restored gradient=1.001171768e-08
Layer normalization and norm clipping agree.
```

The seven rows compare logit-based categorical loss to PyTorch and probabilities and log-sum-exp to SciPy. The binary checks include 14 score-label pairs. The intentionally unsafe NumPy computations suppress warnings only in the small demonstration block, then check the expected failure. A real debugging run should surface the first failure.

### Library calls

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[1000., -1000.], [100., 101.]], dtype=torch.float32)
target = torch.tensor([1, 1])
loss = F.cross_entropy(logits, target, reduction="none")
log_probs = F.log_softmax(logits, dim=-1)
torch.testing.assert_close(loss, -log_probs[torch.arange(2), target])
assert torch.isfinite(loss).all() and loss[0].item() == 2000
```

- Pass raw scores into [cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CrossEntropyLoss.html). Use a log-softmax API when the next operation requires log probabilities. For a binary score use a binary loss that accepts logits directly.
- Check the class or source axis before reducing. A tensor with finite entries and sum one can still violate the expected class margins. Verify a reference row, translation invariance at representable shifts and sample identities.
- In mixed precision choose dtypes by operation. Consider a wider type for sensitive reductions. With a gradient scaler, scale the loss before backward, unscale before inspecting or clipping the gradients, then let the scaler handle the optimizer step and scale update. See the [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html). The CPU demonstration does not benchmark an accelerator or run a full AMP optimizer.
- Set tolerances according to observed numerical error and application requirements. Reduction order and backend kernels can change low-order bits. See [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

## 10. Real-world applications

### Preserving a weak gradient

The study samples 10,000 positive magnitudes uniformly in log base 10 from $10^{-9}$ to $10^{-3}$. A logarithmic distribution gives equal expected weight to each decade. For $g=10^{-8}$, storing $g$ directly in float16 yields zero. Multiplying first gives $1024g=1.024\times10^{-5}$. After half storage and division in wider precision the restored value is about $1.00117\times10^{-8}$.

![The first gradient bins lose most or all values before scaling and none after scaling in this sample](outputs/loss-scaling.png)

The observed 24.30% zero rate belongs to this particular distribution. No zeros in the scaled sample does not guarantee exact values. At the other end, $80\times1024=81,920$ exceeds the half-precision range, whereas $80\times512=40,960$ fits. Scaling trades one risk against another. Bfloat16 has much wider range than float16 but coarser local spacing. The best choice depends on the operations, hardware and measured errors.

### Diagnosing a failing service or training step

1. Capture a small synthetic input with the same shape, dtype and value scale. Check input conversion and retain an independent high-precision baseline.
2. Record the first operation and position where the output violates an invariant. Check non-finite counts, unexpected zero counts and the range of the intermediate before reducing.
3. Reproduce the issue using the original dtype. Compare the direct and stable expressions at the same precision. For gradients, compare a few smooth coordinates over several step sizes.
4. Correct the operation that lost the information. Clipping cannot recover an invalid gradient. A floor inside a logarithm changes the objective. Use the [debugging prompt](outputs/prompt-numerical-debugger.md) to document a minimal regression test.

### Reference scope

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/numerical-stability), [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/13-numerical-stability/docs/en.md), [Python example](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/13-numerical-stability/code/numerical.py), [TypeScript port](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/13-numerical-stability/code/numerical.ts), [Julia port](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/13-numerical-stability/code/numerical.jl) and debugging guide inform this lab. The reference Python variance demonstration uses ordinary Python floats, and its bfloat16 illustration truncates bits. This experiment explicitly rounds each float32 variance operation and uses nearest-even rounding from binary32 to bfloat16. The lesson's halving hint identifies the last power-of-two increment that changes 1. The first lost step is shown separately.

The experiments ran on CPU with synthetic inputs. No live model, GPU benchmark, distributed reduction or deployed Java endpoint was tested.

[Previous · Tensor Operations](../12-tensor-operations/README.md) · [Next · Norms and Distances](../14-norms-and-distances/README.md)
