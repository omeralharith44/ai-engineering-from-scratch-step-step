# 04 · Calculus for ML — Derivatives & Gradients

[Phase 01](../../ROADMAP.md#phase-01) · [Run the lab](main.py) · [Finite differences](calculus.py) · [Model](model.py) · [Checks](compare.py) · [Gradient checklist](outputs/gradient-checks.md)

## 1. The problem

The first row of [the previous layer](../03-matrix-transformations/README.md) was (1, 1). With input (3, 4) it returned 7. Give that output a synthetic target of 10. Allow only the first weight w to change and keep the second contribution fixed at 1 × 4 = 4. There is no bias or activation in this first experiment.

| Weight | Prediction | Signed error | Squared error |
|---:|---:|---:|---:|
| 1 | 3 × 1 + 4 = 7 | 7 − 10 = −3 | 9 |
| 2 | 3 × 2 + 4 = 10 | 10 − 10 = 0 | 0 |
| 3 | 3 × 3 + 4 = 13 | 13 − 10 = 3 | 9 |

The same loss of 9 calls for opposite updates at weights 1 and 3. We need a local measurement of how loss responds to a change in weight. Later, a duplicated batch exposes a second bug in the magnitude of that measurement.

## 2. The concept

A function maps an input to an output. Here the input to the loss function is a candidate weight. The data remain fixed. Write ŷ for the prediction, y for the target and L for squared error.

```math
\hat y=3w+4,\qquad y=10,\qquad L(w)=(\hat y-y)^2=(3w-6)^2=9(w-2)^2
```

Imagine walking along the horizontal weight axis while watching the height L. The **slope** is change in height divided by change in weight. A negative slope means moving a little to the right lowers the loss. A positive slope means moving a little to the left lowers it. The slope at one point is the **derivative**. Its graph is represented locally by the tangent line through that point.

An **average slope** uses two distinct points on the curve. From w = 1 to w = 1.1 the loss falls from 9 to 7.29. That gives (7.29 − 9) / 0.1 = −17.1. A shorter interval gives a better local estimate here.

## 3. Under the hood

```mermaid
flowchart LR
    W["Weight 1"] --> P["Prediction 7"]
    X["Input 3 and fixed term 4"] --> P
    P --> E["Error -3"]
    T["Target 10"] --> E
    E --> L["Loss 9"]
    L --> G["Slope at weight 1 is -18"]
    G --> S["Step at rate 0.05"]
    S --> N["New weight 1.9"]
    N --> V["Recomputed loss 0.09"]
```

Two different small numbers appear in the code. A **difference step** h probes a function without committing to a change. A **learning rate** η scales a gradient to update the parameters. A failed numerical check may call for a different h. A correct gradient followed by a damaging update may call for a smaller η.

When updating multiple parameters, compute all components using the same old values. Pair each logged loss with the parameters used to evaluate it. Step 0 in this lab is the initial state. Step 1 is the state after one update and a fresh evaluation.

## 4. Mathematics

### From a secant to a tangent

For a scalar function f at input x, move by a nonzero amount h. The secant connects two points on the graph. Its slope is the change in f divided by h. As h approaches zero from either side, a common limiting slope gives the derivative. The prime and the d/dx notation name the same operation.

```math
f'(x)=\frac{df}{dx}=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}
```

For f(x) = x², first expand and simplify at nonzero h.

```text
((x + h)² − x²) / h
= (x² + 2xh + h² − x²) / h
= (2xh + h²) / h
= h(2x + h) / h
= 2x + h
```

Taking the limit gives 2x. At x = 2, the derivative is 4. Division by zero never occurs. Applying the same reasoning to the single-weight loss gives an exact expression for every finite change.

```text
L(w + h) − L(w) = 9[(w − 2 + h)² − (w − 2)²]
                 = 18(w − 2)h + 9h²
Average slope    = 18(w − 2) + 9h
Derivative       = 18(w − 2)
```

At w = 1 the derivative is 18 × (−1) = −18. At w = 3 it is 18 × 1 = 18. Both losses are 9. With h = 0.01, the first-order prediction of the change at 1 is −18 × 0.01 = −0.18. The actual change is −0.18 + 9 × 0.0001 = −0.1791.

### Numerical and analytical checks

The formula derived above is analytical. A **central difference** compares the values on opposite sides of a point. The interval length is (w + h) − (w − h) = 2h.

```math
L'(w)\approx\frac{L(w+h)-L(w-h)}{2h}
```

At w = 1 and h = 0.01 the two losses are 9 × 0.99² = 8.8209 and 9 × 1.01² = 9.1809. The estimate is (8.8209 − 9.1809) / 0.02 = −0.36 / 0.02 = −18. Both sides contain the same quadratic term, which cancels. A general smooth function can still have higher-order errors.

- For exp at 2, the observed absolute errors for h = 0.1, 0.00001 and 1e−14 were 1.23e−2, 1.37e−10 and 4.44e−3. Subtracting almost equal floating-point values can erase useful digits.
- For |x| at zero the central estimate is zero because |h| = |−h|. The left slope is −1 and the right slope is +1. No two-sided derivative exists. ReLU also has a corner at zero, with one-sided slopes 0 and 1.

### Common derivatives and a binary objective

Here e is the base of the natural exponential, approximately 2.71828. The natural logarithm ln reverses that exponential. Trigonometric inputs are in radians.

| Function | Derivative | Domain or interpretation |
|---|---|---|
| Constant c | 0 | A fixed value cannot change |
| x³ | 3x² | At x = 2 this gives 3 × 4 = 12 |
| sin(x) | cos(x) | Angles in radians |
| exp(x) | exp(x) | Also written eˣ |
| ln(x) | 1/x | x > 0 |
| 1/x | −1/x² | x ≠ 0 |
| wx + b | x with respect to w, 1 with respect to b, w with respect to x | Hold the other two inputs fixed |

A sigmoid converts a raw score z into a value p between 0 and 1. For a binary label y, binary cross-entropy penalizes assigning a low probability to the observed class.

```math
p=\sigma(z)=\frac{1}{1+e^{-z}},\qquad
B=-y\ln p-(1-y)\ln(1-p)
```

The derivative of sigmoid is e⁻ᶻ / (1 + e⁻ᶻ)² = p(1 − p). The derivative of B with respect to **probability** is −y/p + (1 − y)/(1 − p). For a small change in **score**, multiply these local rates by the chain rule.

```math
\frac{dB}{dz}=\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)
=-y(1-p)+(1-y)p=p-y
```

At z = 0 and y = 1, p = 1/(1 + 1) = 0.5 and B = −ln(0.5) ≈ 0.693147. The rate with respect to p is −2. The rate with respect to z is −2 × 0.25 = −0.5. The [implementation](model.py) evaluates the loss directly from scores to avoid taking a logarithm of an underflowed probability. Lesson 05 develops the chain rule and automatic differentiation.

### Partial derivatives and the gradient

A partial derivative changes one coordinate while all other coordinates stay fixed. For f(x, y) = x² + 3xy + y² the x partial is 2x + 3y because y² is constant. The y partial is 3x + 2y because x² is constant. At (1, 2) these are 2 + 6 = 8 and 3 + 4 = 7.

The symbol ∂ marks a partial derivative. The symbol ∇, pronounced nabla, collects these rates into a **gradient**. For a scalar loss and parameter vector θ, a small displacement Δ changes the loss by approximately the dot product ∇L · Δ. For a fixed small Euclidean length, this dot product is most negative in the direction opposite a nonzero gradient.

```math
\theta_{\rm new}=\theta-\eta\nabla L(\theta),\qquad
\Delta L\approx -\eta\|\nabla L\|^2
```

This is a local argument. For one free weight, w starts at 1 and the slope is −18. At η = 0.05, the new weight is 1 − 0.05 × (−18) = 1.9 and the loss is 9 × (−0.1)² = 0.09. At η = 0.15 it lands at 3.7 with loss 9 × 1.7² = 26.01. Even a step that crosses the minimum can help, as η = 0.10 shows.

For this quadratic, subtract 2 from the update to get w_new − 2 = (1 − 18η)(w − 2). Away from the minimum, loss falls precisely when |1 − 18η| < 1, or 0 < η < 1/9. This bound belongs to this single-weight example.

### A trainable line with two examples

Start a separate model ŷ = wx + b. The second parameter b is now a trainable bias initialized to 4. The training pairs are (1, 6) and (3, 10). Keep (2, 8) aside to check the line between the two training inputs.

For row i, let rᵢ = wxᵢ + b − yᵢ. Mean squared error (MSE) is the sum of squared errors divided by the number n of examples. The symbol Σ means to add one term per row.

```math
L=\frac{1}{n}\sum_{i=1}^n r_i^2,\qquad
\frac{\partial L}{\partial w}=\frac{2}{n}\sum_{i=1}^n r_ix_i,\qquad
\frac{\partial L}{\partial b}=\frac{2}{n}\sum_{i=1}^n r_i
```

Changing w by h changes a residual to rᵢ + hxᵢ. Squaring and subtracting rᵢ² leaves 2rᵢhxᵢ + h²xᵢ². Divide by h and take the limit to get 2rᵢxᵢ. Changing b by h adds h to the residual, giving 2rᵢ by the same argument. The mean applies to both sums.

| x | y | Prediction at (1, 4) | r | r² | 2rx | 2r |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 5 | −1 | 1 | −2 | −2 |
| 3 | 10 | 7 | −3 | 9 | −18 | −6 |
| Mean | | | | 5 | −10 | −4 |

Compute both updates from this table. Weight becomes 1 − 0.05 × (−10) = 1.5. Bias becomes 4 − 0.05 × (−4) = 4.2. Predictions are now 5.7 and 8.7. New MSE is ((−0.3)² + (−1.3)²)/2 = (0.09 + 1.69)/2 = 0.89.

**Batch duplication check.** With the same mean loss, duplicating all rows leaves both derivatives unchanged. Accidentally summing gradients at the same rate produces a loss of 0.16 with two rows and 8.84 with four. A single favorable result can hide the bug. A sum is a valid choice if the objective and step size are defined consistently.

### Jacobian, Hessian and the previous matrix

For m outputs and d inputs, a **Jacobian** has m rows and d columns. Entry (i, j) measures the change of output i with respect to input j. For the previous map F(x, y) = (x + y, 2x − y), the rows are (1, 1) and (2, −1). Its Jacobian is the original weight matrix. A constant bias would add zero to every derivative.

A **second derivative** measures the change in the first derivative. For x³ we get 3x² and then 6x. At 2 the second derivative is 12. A **Hessian** is the Jacobian of the gradient of a scalar function. Its entries are second partial derivatives.

For the two training rows, the gradient for arbitrary parameters is (10w + 4b − 36, 4w + 2b − 16). This follows by inserting the two residuals w + b − 6 and 3w + b − 10 into the means above. Differentiate each row again.

```math
H=
\begin{bmatrix}
10 & 4 \\
4 & 2
\end{bmatrix}
\quad\Longrightarrow\quad
\lambda^2-12\lambda+4=0
\quad\Longrightarrow\quad
\lambda=6\pm\sqrt{32}
```

At (2, 4) both residuals vanish. The two positive eigenvalues, approximately 0.3431 and 11.6569, identify a strict local minimum. Zero squared error also proves this is a global minimum. A local minimum need only be lowest in its neighborhood.

At a stationary point of a twice continuously differentiable function, all strictly negative Hessian eigenvalues indicate a strict local maximum. Mixed positive and negative signs indicate a saddle. For x² − y² the gradient is zero at (0, 0), yet moving along x increases the value while moving along y decreases it. For x⁴ + y² at the origin one eigenvalue vanishes and the test is inconclusive. The nonnegative terms still prove a minimum directly.

For numerical curvature, the diagonal entries use the two neighboring values minus twice the center, divided by h². The mixed entry combines four corners, subtracting the off-diagonal corners from the diagonal ones and dividing by 4h². Small rounding differences can alter classifications near zero.

### Taylor approximations and accumulation

For a smooth scalar function near x, keep its value, slope and curvature to form a local quadratic approximation.

```math
f(x+h)\approx f(x)+f'(x)h+\tfrac12 f''(x)h^2
```

The factor 1/2 compensates for the second derivative of h² being 2. For the one-weight loss at 1, use f = 9, f′ = −18, f″ = 18 and h = 0.01. The tangent predicts 8.82. The extra term is 0.5 × 18 × 0.0001 = 0.0009. The quadratic gives 8.8209 exactly in real arithmetic because the loss itself is quadratic. For exp near 1 the second-order approximation at 1.1 gives 3.003701 versus 3.004166. Accuracy depends on the function and displacement.

For positive curvature, minimizing this small quadratic model gives the one-dimensional Newton step h = −f′(x)/f″(x). Here it gives 18/18 = 1, landing exactly at 2. A flat or downward-curving model needs extra care. A dense Hessian for d parameters stores d² entries.

A definite **integral** accumulates signed area. For a simple density p(x) = 2x on [0, 1], the entire triangle has area 1 × 2 / 2 = 1. Over [0, 0.5] the height reaches 1, giving 0.5 × 1 / 2 = 0.25. In the notation below, the bounds specify the interval and dx identifies its variable.

```math
\int_0^{0.5}2x\,dx=0.25
```

The code divides the interval into strips, multiplies each width by the height at its midpoint and adds the areas. This is exact for a straight line. An expected loss averages a loss against a probability distribution. The batch mean is its sample counterpart. Probability and information theory follow in later lessons.

## 5. Visualization

![Gradient descent on equal-loss contours for the fitted line](outputs/descent.svg)

Each blue curve joins parameter pairs with equal MSE. At A both examples are underpredicted. Raising either parameter helps locally, even though the initial bias is already 4. At B the weight is still too small. At C the bias partly compensates for it. The path then bends toward D as the two parameters settle. The long narrow contours reflect the two different curvatures.

## 6. Build from scratch

The [core model](model.py) makes a single pass over the rows. It collects the squared errors and both slopes before taking any step.

```python
for x, target in samples:
    error = weight * x + bias - target
    squared_error += error * error
    dw += 2 * error * x
    db += 2 * error
```

Divide all three accumulators by the same row count. The [numerical check](calculus.py) perturbs one coordinate at a time and uses the actual floating-point distance between neighbors. This gives a separate way to check the algebra. The [driver](main.py) prints both results before training.

## 7. Code explanation

- A Python callable such as `lambda p: mse_and_gradient(p)[0]` selects the scalar objective. In Java a `ToDoubleFunction<double[]>` could serve a similar purpose. A Java array remains mutable even through a final reference. Here tuples of numbers keep the baseline fixed during probes.
- In `update`, `zip(..., strict=True)` pairs parameters with slopes and rejects unequal lengths. Returning a fresh tuple makes simultaneous updates explicit.
- The gradient probe takes 2d function evaluations for d inputs. Tuple slicing also costs O(d²) time overall and O(d) temporary space. With n rows, the two-parameter analytical calculation costs O(n) time and O(1) auxiliary space per step. A dense d-feature version costs O(nd) time and O(d) gradient storage.
- `--details` also compares a one-dimensional square and two bowls, including one centered at (3, −1). An isolated comparison on x⁴ − 3x² uses velocity v_new = m v − 0.02 f′(x) and x_new = x + v_new. At x = 0.5 with initial velocity zero, the plain update took 65 steps and m = 0.5 took 42 to reach |f′| < 1e−6 with positive curvature. This is one example. The optimizer family is covered in Lesson 08.

## 8. Execution

From the project root in Windows PowerShell, use the [project interpreter](../../README.md#quick-start). The extended command disables site packages.

```powershell
$lab = '.\01-math-foundations\04-calculus-for-ml'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -m unittest discover -s $lab -v
```

Default output from the local run

```text
One free weight | w=1 prediction=7 target=10 loss=9
Slope | formula=-18 central=-18.000000
At w=1.01 | tangent=8.8200 quadratic=8.8209 actual=8.8209
rate=0.05 | w=1.90 loss=0.0900
rate=0.10 | w=2.80 loss=5.7600
rate=0.15 | w=3.70 loss=26.0100
Trainable line | x=1 and x=3
Gradient | formula=(-10.0, -4.0) central=(-10.000000, -4.000000)
rows=2 | initial=5.00 mean step=0.89 sum step=0.16
rows=4 | initial=5.00 mean step=0.89 sum step=8.84
step=  0 | w=1.000000 b=4.000000 mse=5.000000e+00
step=  1 | w=1.500000 b=4.200000 mse=8.900000e-01
step= 10 | w=1.876690 b=4.297312 mse=1.777508e-02
step=100 | w=1.974053 b=4.062641 mse=7.887372e-04
step=600 | w=1.999995 b=4.000011 mse=2.404109e-11
Unused input x=2 | predicted=8.000002 target=8
```

All 34 [calculus](tests/test_calculus.py) and [model](tests/test_model.py) tests passed. The output rounds each figure for display. The remaining error is small and nonzero. The held-out point checks interpolation on a synthetic line. It cannot establish performance on real traffic.

## 9. Production approach

The [optional dependencies](requirements.txt) support independent CPU checks in [compare.py](compare.py).

```powershell
& $python -B "$lab\compare.py"
& $python -B "$lab\compare.py" --torch
```

```text
NumPy 2.5.5 | 601 states, least squares, Jacobian and Hessian passed
PyTorch 2.15.0+cpu | CPU float64 | loss=5 gradient=[-10.0, -4.0] gradcheck passed
PyTorch | Hessian and 10 binary loss values and slopes passed
```

NumPy builds a design matrix X with rows (1, 1) and (3, 1). Its last column multiplies the bias. The vector calculation is 2 Xᵀ(Xθ − y)/n. We compare the loss, parameters and derivatives at every state, then verify the fitted line with least squares and the curvature with [eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html).

PyTorch checks the mean loss, derivatives and Hessian with double precision on CPU. [gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html) supplies a finite-difference check. The [combined binary loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) handles raw scores directly, including the extreme inputs ±1000 used here. Use the [checklist](outputs/gradient-checks.md) when comparing a custom operation to a library.

## 10. Real-world applications

- **Regression.** A service could estimate processing time from queue depth. Verify units, feature order and scaling at the Java boundary. Evaluate on independent traffic before deployment.
- **Debugging training.** Logging post-update parameters with pre-update loss obscures which model produced a metric. Save and compare consistent snapshots. Repeating rows is a useful diagnostic for a mean of independent contributions.
- **Neural networks.** Linear layers have simple local derivatives. Later lessons combine these local rates, sum contributions from shared paths and compute gradients without constructing a dense Hessian.

[Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/calculus-for-ml) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/04-calculus-for-ml/code/derivatives.py)

[Previous · Matrix Transformations & Eigenvalues](../03-matrix-transformations/README.md) · [Next · Chain Rule & Automatic Differentiation](../05-chain-rule-and-autodiff/README.md)
