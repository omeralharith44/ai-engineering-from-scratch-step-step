# 02 · Linear Regression from Scratch

[Previous · What Is Machine Learning](../01-what-is-machine-learning/README.md) · [ML Fundamentals](../../ROADMAP.md#phase-02) · [Execution](#8-execution) · [Regression guide](outputs/regression-guide.md)

## 1. The Problem

A backend shows the same completion estimate for every incoming job. An empty queue and three jobs ahead get the same estimate. The previous lesson predicted a service category. This time the caller needs a duration in milliseconds, measured from acceptance to completion.

Start with [three synthetic observations](examples/queue.csv) from a simplified single-worker queue. Treat request size as fixed here. A later experiment allows size to vary.

| Jobs ahead $x$ | Measured time $y$ in ms |
| ---: | ---: |
| 0 | 2 |
| 1 | 5 |
| 2 | 8 |

The job with three ahead is our first forecast. It falls just outside the training range. We can check our computation against an exact line here. A real queue could change behavior at higher loads.

## 2. The Concept

Every additional job in the table adds 3 ms. The incoming job also needs 2 ms when the queue is empty. A model that represents both effects is

$$
\hat y=wx+b.
$$

The slope $w$ measures milliseconds per job. The intercept $b$ gives the prediction at zero jobs. The actual outcome is $y$ and the model output is $\hat y$. We learn $w$ and $b$ from paired observations. A slope is a conditional association. Establishing a causal effect requires more evidence.

This is **simple linear regression**. With $d$ features the prediction becomes $\hat y=b+\sum_{j=1}^d w_jx_j$. Each coefficient measures the change for one unit of its feature holding the other features fixed. In two input dimensions the fitted surface is a plane. More generally it is an affine hyperplane. The term linear refers to the parameters.

## 3. Under the Hood

For $n$ examples the input matrix $X$ has shape $(n,d)$, the weight vector $w$ has shape $(d,)$ and the intercept is a scalar. The target vector and predictions each have shape $(n,)$. In the first example the three rows are `[(0,), (1,), (2,)]`. The comma makes each entry a one-element tuple.

```mermaid
flowchart TD
    A[Freeze training rows and targets] --> B[Start with zero weights and bias]
    B --> C[Predict on all training rows]
    C --> D[Calculate errors, MSE and gradients]
    D --> E[Record a snapshot]
    E --> F{Update budget reached?}
    F -->|No| G[Update all parameters together]
    G --> C
    F -->|Yes| H[Return fitted weights and bias]
    H --> I[Compare candidates on validation data]
    I --> J[Freeze choice and evaluate on test data]
    H --> K[Predict a duration from a new row]
```

One **epoch** processes all training rows once. This lab uses full-batch gradient descent, so one epoch produces one update. The learning rate, number of updates and optional penalty are hyperparameters. They control training. The separate fitted value contains only coefficients and an intercept. Inference needs no target, gradient or training history.

A snapshot at epoch zero describes the untouched parameters. A snapshot at epoch one describes the result of exactly one update. Each loss and derivative in the [trace](outputs/training.csv) belongs to the parameters on that same row.

## 4. Mathematics

### A cost for comparing lines

Let $i$ index rows and define the signed training error as $e_i=\hat y_i-y_i$. A negative value means the prediction was low. The per-example loss is $e_i^2$. Squaring prevents cancellation, makes a double miss cost four times as much and produces a smooth objective.

$$
J(w,b)=\operatorname{MSE}=\frac{1}{n}\sum_{i=1}^n(wx_i+b-y_i)^2.
$$

MSE is measured in squared milliseconds. It measures vertical prediction errors at fixed inputs. A constant prediction of 5 gives errors $(3,0,-3)$. Their signed mean is zero, yet the MSE is $(9+0+9)/3=6$.

### Deriving the two updates

Recall the [chain rule](../../01-math-foundations/05-chain-rule-and-autodiff/README.md). Differentiating one square gives $2e_i$. The derivative of $e_i$ with respect to the weight is $x_i$. The derivative with respect to the bias is 1. Multiplying along each path and averaging gives

$$
\frac{\partial J}{\partial w}=\frac{1}{n}\sum_i 2e_ix_i,
\qquad
\frac{\partial J}{\partial b}=\frac{1}{n}\sum_i 2e_i.
$$

A row with $x_i=0$ still informs the intercept. A large $x_i$ can magnify the slope gradient. The factor 2 follows from using MSE without a factor of one half.

Let $t$ count completed updates and $\eta$ be the positive learning rate. Move opposite the gradient because it points toward local increase. Both derivatives must use the same old parameters.

$$
w_{t+1}=w_t-\eta\,\partial_w J(w_t,b_t),\qquad
b_{t+1}=b_t-\eta\,\partial_b J(w_t,b_t).
$$

### Two complete steps

Start at $w_0=b_0=0$ and choose $\eta=0.15$ for this small example.

| $x_i$ | $y_i$ | Prediction | $e_i$ | $e_ix_i$ | $e_i^2$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 0 | -2 | 0 | 4 |
| 1 | 5 | 0 | -5 | -5 | 25 |
| 2 | 8 | 0 | -8 | -16 | 64 |
| Sum | | | -15 | -21 | 93 |

The initial cost is $93/3=31$. The slope derivative is $2(-21)/3=-14$ and the bias derivative is $2(-15)/3=-10$. Subtract each scaled derivative.

$$
w_1=0-0.15(-14)=2.1,\qquad b_1=0-0.15(-10)=1.5.
$$

The forecast at three jobs is $2.1(3)+1.5=7.8$ ms. It does not enter the gradient.

| $x_i$ | $y_i$ | Prediction | $e_i$ | $e_ix_i$ | $e_i^2$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 1.5 | -0.5 | 0 | 0.25 |
| 1 | 5 | 3.6 | -1.4 | -1.4 | 1.96 |
| 2 | 8 | 5.7 | -2.3 | -4.6 | 5.29 |
| Sum | | | -4.2 | -6.0 | 7.50 |

Now $J_1=7.50/3=2.5$, $\partial_wJ=-4$ and $\partial_bJ=-2.8$. The second update produces $w_2=2.1+0.6=2.7$ and $b_2=1.5+0.42=1.92$. Training errors become $(-0.08,-0.38,-0.68)$. The new MSE is $(0.0064+0.1444+0.4624)/3=0.2044$. The forecast becomes $2.7(3)+1.92=10.02$ ms.

### Direct solution and the normal equations

At a minimum the bias derivative gives $\sum_i(wx_i+b-y_i)=0$. Divide by $n$ to get $w\bar x+b-\bar y=0$, where the bars denote sample means. Substitute $b=\bar y-w\bar x$ into the slope equation. Since the errors sum to zero we can replace $x_i$ there by $x_i-\bar x$.

$$
0=\sum_i(x_i-\bar x)\big[w(x_i-\bar x)-(y_i-\bar y)\big].
$$

Collect terms and divide by the nonzero spread.

$$
w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},
\qquad b=\bar y-w\bar x.
$$

The means are 1 and 5. The centered columns are $(-1,0,1)$ and $(-3,0,3)$. The cross-product sum is $3+0+3=6$ and the squared spread is $1+0+1=2$. Hence $w=6/2=3$, $b=5-3(1)=2$ and the forecast is **11 ms**. Constant inputs leave the slope unidentified. The direct solver reports this explicitly.

For multiple features, append a column of ones to $X$ to obtain $A$. Stack the weights and bias in $\beta$. Differentiating $\lVert A\beta-y\rVert_2^2/n$ gives $2A^\mathsf{T}(A\beta-y)/n$. Setting it to zero yields the normal equations

$$
A^\mathsf{T}A\beta=A^\mathsf{T}y.
$$

For our three rows the left matrix is $[[5,3],[3,3]]$ and the right side is $[21,15]^\mathsf{T}$. Subtraction of the equations gives $2w=6$. The Hessian $2A^\mathsf{T}A/n$ is positive semidefinite since its quadratic form is $2\lVert Av\rVert^2/n$ for any vector $v$. Full column rank makes the solution unique. Explicit inversion is unnecessary. See [Linear Systems](../../01-math-foundations/17-linear-systems/README.md) for QR and conditioning.

### Step size and scaling

The loss is a convex quadratic. For the hand example the Hessian is $[[10/3,2],[2,2]]$. Its largest eigenvalue is $(8+2\sqrt{10})/3\approx4.775$. Along a direction of curvature $h$ the parameter error is multiplied by $1-\eta h$ at each update. Shrinkage needs $|1-\eta h|<1$. Here the upper rate bound is $2/4.775\approx0.419$. This explains the growing error at 0.45. The bound depends on the design matrix. See [Optimization](../../01-math-foundations/08-optimization/README.md).

When one input is in thousands and another is in units, standardize each feature $j$ with training mean $\mu_j$ and population standard deviation $s_j$. Use divisor one for a constant training column.

$$
z_j=(x_j-\mu_j)/s_j.
$$

If $a_j$ is the standardized weight and $c$ the fitted intercept, expand $c+\sum_j a_j z_j$ to recover $w_j=a_j/s_j$ and $b=c-\sum_j w_j\mu_j$. The target stays in milliseconds. The exported model accepts raw values. Applying standardization again would give wrong predictions.

### Curved inputs and Ridge

Use powers of one input to fit $\hat y=b+w_1x+w_2x^2$. The prediction curves with $x$ and remains linear in the coefficients. Higher powers can fit noise. Compare independent rows before choosing a degree.

Ridge adds a nonnegative penalty controlled by $\lambda$ on standardized weights. The intercept is excluded.

$$
J_{\rm ridge}=\operatorname{MSE}+\lambda\sum_j w_j^2,\qquad
\partial_{w_j}J_{\rm ridge}=\frac2n\sum_i e_ix_{ij}+2\lambda w_j.
$$

The added derivative pulls weights toward zero. The total norm can shrink while validation error rises. Ordinary least squares (OLS) uses $\lambda=0$.

### Reading the metrics

MAE averages $|e_i|$. RMSE is $\sqrt{\operatorname{MSE}}$. Both use milliseconds. RMSE gives large errors more influence. For nonconstant evaluation targets,

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.
$$

For the first update the numerator is 7.5 and the denominator is $9+0+9=18$, so $R^2=1-7.5/18\approx0.5833$. Perfect predictions give 1. A score below zero means greater squared error than the evaluation mean. This mean defines the denominator. A deployable constant baseline uses the **training** mean. For a constant target the denominator vanishes and our implementation returns `None`.

## 5. Visualization

![The line moves toward three observations. A high rate increases MSE while two lower rates decrease it.](outputs/learning.png)

The left panel compares lines along the same training path. The right panel changes only the learning rate. Its logarithmic axis makes small and large losses visible together.

![A line and two polynomial fits on noisy data, followed by actual minus predicted time for the held-out workload.](outputs/diagnostics.png)

These panels show different experiments. The residual plot uses the conventional observed minus predicted sign. A positive residual means the job took longer than expected. Training used the opposite sign for convenience in differentiation. Squared error is identical under either convention.

## 6. Build From Scratch

[regression.py](regression.py) provides one model, a full-batch trainer, a direct slope solver, a fitted input transform and metrics. [experiments.py](experiments.py) separates data generation and candidate definitions from optimization. The small example in [main.py](main.py) can be reduced to these calls.

```python
from experiments import tiny
from regression import fit, fit_line

X, y = tiny()
history = []
model = fit(X, y, rate=0.15, epochs=100, history=history)
direct = fit_line([row[0] for row in X], y)
print(model.predict_one((3,)))
print(direct.predict_one((3,)))
```

The standard library core uses explicit sums. Each step computes a single error vector, reuses it for all weights and then constructs a new frozen model. During inference only the dot product and intercept remain.

## 7. Code Explanation

| Code | Purpose |
| --- | --- |
| `check_pairs(X, y)` | Verify dimensions and finite numeric inputs before entering the loop. |
| `dot(model.weights, row) + model.bias - target` | Compute one signed prediction error. |
| `fsum(e * row[j] for e, row in zip(errors, X, strict=True))` | Accumulate the contribution of feature $j$ without silently truncating mismatched inputs. |
| `2 * weighted_error / n + 2 * l2 * w` | Combine the mean data gradient with the penalty derivative. |
| `LinearModel(weights, model.bias - rate * step.db)` | Store both updates together. Earlier entries in the history keep their original values. |
| `scaler.raw_model(model)` | Convert the fitted model to caller units before exporting it. |

A frozen dataclass resembles a Java record. Tuple weights keep the contents immutable as well. The trainer acts like a factory. The model can be injected into an inference handler without retaining the training data.

For $n$ rows, $d$ features and $T$ updates, full-batch descent costs $O((T+1)nd)$ including the final measurement. Scratch memory is $O(n+d)$ beyond the inputs. Keeping every snapshot adds $O(Td)$. One prediction costs $O(d)$. The centered one-feature solver takes $O(n)$ time and uses $O(n)$ space here. A dense normal-equation solve costs $O(nd^2+d^3)$ time with a Gram matrix of size $O(d^2)$. Conditioning and feature count matter alongside row count.

## 8. Execution

From the project root in Windows PowerShell, run the demo and tests without site packages.

```powershell
$lab = '.\02-ml-fundamentals\02-linear-regression'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
```

The [optional libraries](requirements.txt) were present. In a fresh environment install them with `& $python -m pip install -r "$lab\requirements.txt"`. Run the demo first because the figures read its outputs.

```powershell
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

### Recorded trace

```text
Epoch        w         b        MSE      prediction(3)
    0   0.000000  0.000000         31      0.000000
    1   2.100000  1.500000        2.5      7.800000
    2   2.700000  1.920000     0.2044     10.020000
    5   2.944920  2.065080 0.00212254     10.899840
  100   2.999988  2.000017 1.21755e-10     10.999980
```

The forecast differs from the direct solution by 0.00001969 ms. At 12 updates, rates 0.015, 0.15 and 0.45 produced MSE values 5.21208, 0.000592762 and 863.18.

### Independent request simulation

For jobs ahead $q$ from 0 to 10 and payload $k$ from 64 to 2,048 KiB the generator uses $y=2+3q+0.004k+\epsilon$ ms. The uniform perturbation $\epsilon$ ranges from -1.5 to 1.5 ms. Train, validation and test contain 140, 30 and 30 rows drawn with seeds 71, 72 and 73. Standardization uses only training inputs.

- At rate 0.15 one raw update produced MSE of $7.79171\times10^{13}$. Standardizing inputs reduced the one-step MSE to 290.111.
- Validation RMSE was 9.2091 ms for the training mean, 0.9267 ms for OLS and 1.1997 ms for Ridge with $\lambda=0.1$. The standardized weight norm fell from 10.2770 to 9.3647 with Ridge. OLS won on validation.
- The [selected model](outputs/model.json) predicts 13.0585 ms for 3 jobs and 500 KiB. On [30 test requests](outputs/residuals.csv) MAE was 0.7037 ms, RMSE was 0.8349 ms and $R^2$ was 0.990807. The constant training mean gave test RMSE of 8.8260 ms.

### A curve with known ground truth

The simulator uses $12+4x+5x^2$ plus independent noise with standard deviation 0.8 ms. Fit on 11 equally spaced points from -1 to 1 and validate on the 10 midpoints. [Recorded fits](outputs/curves.csv) use standardized power columns and full-batch descent.

| Degree | Train RMSE (ms) | Validation RMSE (ms) | Pooled error against clean curve over 100 fits (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 1.8904 | 1.5938 | 1.5703 |
| 2 | 0.4570 | 0.2979 | 0.3874 |
| 5 | 0.4289 | 0.2653 | 0.5476 |

Degree five won on one noisy validation set. In a separate controlled experiment NumPy fit each degree on the same 100 noisy training realizations and measured pooled RMSE against 201 noise-free grid values per fit. The quadratic recovered the underlying curve more closely on average. Only a simulator gives access to this exact underlying response.

All 40 distinct [regression](tests/test_regression.py) and [workload](tests/test_workload.py) tests passed both with and without site packages. Checks include finite differences, simultaneous updates, constant inputs, negative scores, scaling, overflow and replay of the saved coefficients.

## 9. Production Approach

[compare.py](compare.py) uses a design matrix with a final column of ones. NumPy computes the gradient as `2 * design.T @ errors / len(y)`. With $n$ rows this multiplies a $(d+1,n)$ matrix by an $(n,)$ vector. A target shaped $(n,1)$ could trigger an unintended $(n,n)$ subtraction.

The comparison checks six snapshots, the normal equations, NumPy least squares and [scikit-learn LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html) on matched data. Production solvers typically use a stable least-squares factorization. Forming the Gram matrix squares the condition number for full-rank inputs.

[Scikit-learn Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) uses a **sum** of squared errors plus a penalty. Multiplying the entire local objective by $n$ leaves its minimizer unchanged. Set `alpha = n * l2`, giving 14 for 140 rows at 0.1. The largest validation prediction gaps across the independent methods were $1.421\times10^{-14}$ ms for OLS and $2.132\times10^{-14}$ ms for Ridge. The largest polynomial gap was $1.119\times10^{-9}$ ms.

A Java caller can supply named fields `jobs_ahead` and `payload_kib`. A Python handler validates units, bounds and feature order before calling `predict_one`. The stored weights already operate on raw inputs. Package feature definitions, training range and model version with a release. Check residuals across traffic groups and time. No live backend or deployment was used.

## 10. Real World Applications

Examples include completion estimates, throughput planning and baseline resource forecasts. A linear conditional mean is a useful starting assumption if each increment has a reasonably steady effect. Independent observations and stable error variance matter for classical uncertainty estimates. Fitting the line itself does not require normally distributed errors. Shared queues, saturation, large outliers and new request types can violate the simple model. A predicted mean cannot guarantee a deadline or a tail percentile. See the [decision guide](outputs/regression-guide.md).

### Course alignment

Reviewed the [phase index](https://aiengineeringfromscratch.com/phase/ml-fundamentals), [course lesson](https://aiengineeringfromscratch.com/learn/ml-fundamentals/linear-regression), [online notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/02-ml-fundamentals/02-linear-regression/docs/en.md) and [local reference revision](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/02-linear-regression). The reference Python and Rust programs add an explicit split to the short worked example. The Python library example draws a new dataset. This lab compares implementations on matching inputs. The Julia demo handles constant inputs separately and omits the polynomial section. The reference had no separate software tests. Python ran locally. Julia and Rust were reviewed only.

[Previous · What Is Machine Learning](../01-what-is-machine-learning/README.md) · [Next · Logistic Regression & Classification](../../ROADMAP.md#phase-02)
