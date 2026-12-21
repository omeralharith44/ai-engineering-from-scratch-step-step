# 08 · Optimization — Gradient Descent Family

[Phase 01](../../ROADMAP.md#phase-01) · [Program](main.py) · [Update rules](optimizers.py) · [Experiments](experiments.py) · [PyTorch checks](compare.py) · [Selection guide](outputs/prompt-optimizer-guide.md)

## 1. The problem

Two training runs first reached a loss below 0.0001 on update 767. One stayed below that threshold for the rest of 5,000 updates. The other climbed above it repeatedly, including on update 4,849. A log that stores only the first success hides the difference.

The runs used the same starting weights, gradients, Adam parameters and initial learning rate. Their learning rates began to differ on update 1,001. This lab reproduces the result and separates the effects of sampling, optimizer memory and step size.

## 2. The concept

A loss L assigns a cost to weights w. An optimizer chooses successive weights to reduce that cost. Let g be the gradient, the vector of partial derivatives of L at the current weights. For a small displacement Δw, the first-order change in loss is approximately the dot product g · Δw. In a direction of fixed length this product is smallest when the direction points opposite g.

Choose Δw = −ηg, where η (eta) is the learning rate. Substitution gives ΔL ≈ −η(g · g) = −η Σᵢ gᵢ². For positive η and a nonzero gradient this local prediction is negative. A long step may leave the region where that approximation is accurate.

Two decisions recur throughout this lab.

- **Sampling** selects which observations contribute to the gradient. Full batch uses all observations. Stochastic gradient descent (SGD) in its single-example form uses one randomly selected observation. Mini-batches lie between these extremes.
- **Updating** converts a gradient and any stored history into a new weight vector. A momentum update can use a full gradient, just as Adam can use a mini-batch. The Rosenbrock benchmark is deterministic. The ten-observation likelihood fit actually shuffles data.

## 3. Under the hood

```text
Current weights + observations
            |
       Forward pass
            |
           Loss
            |
      Differentiate
            |
     Gradient vector ------ Previous optimizer state
            |                         |
            +----------+--------------+
                       |
           Direction and new memory
                       |
             Apply scheduled rate
                       |
                 New weights
```

[Lesson 05](../05-chain-rule-and-autodiff/README.md) computed derivatives by reverse accumulation. Here the gradient is an input to an update rule. Every coordinate uses the same old weights. Recomputing a partial derivative after updating a different coordinate changes the method.

An epoch is one pass over the training data. One update applies a gradient. In this experiment, ten records with batch size two give five updates per epoch. Shuffling happens once per epoch with a local seeded generator. The final batch may be shorter, so its mean uses its actual length.

## 4. Mathematics

### 4.1 A learning rate with an exact stability boundary

Reuse [the single-weight loss](../04-calculus-for-ml/README.md). The prediction is 3w + 4 and the target is 10. The squared error and derivative are

```math
L(w)=(3w+4-10)^2=9(w-2)^2,\qquad L'(w)=18(w-2).
```

The best weight is 2. Let wₜ be the weight after t updates and eₜ = wₜ − 2 its signed error in weight space. Substitute the derivative into the plain gradient descent rule.

```math
\begin{aligned}
w_{t+1}&=w_t-\eta\,18(w_t-2)\\
w_{t+1}-2&=(1-18\eta)(w_t-2)\\
e_{t+1}&=(1-18\eta)e_t.
\end{aligned}
```

For any nonzero starting error its magnitude shrinks exactly when |1 − 18η| < 1. Subtract 1 from −1 < 1 − 18η < 1 to get −2 < −18η < 0. Divide by −18, reversing both inequalities. The resulting range is 0 < η < 1/9. This bound belongs to this quadratic. Multiplying the loss by another constant changes its derivative and safe rates.

| Rate η | Error multiplier | First weights from w₀ = 1 | Interpretation |
|---|---:|---|---|
| 0.01 | 0.82 | 1 → 1.18 → 1.3276 | Stays on one side |
| 1/18 | 0 | 1 → 2 → 2 | Reaches the minimum in one step |
| 0.10 | −0.80 | 1 → 2.8 → 1.36 | Crosses the minimum while approaching it |
| 1/9 | −1 | 1 → 3 → 1 | Oscillates forever in exact arithmetic |
| 0.12 | −1.16 | 1 → 3.16 → 0.6544 | Moves farther away |

At η = 0.10 the first gradient is 18(1 − 2) = −18. The new weight is 1 − 0.10(−18) = 2.8. The loss falls from 9 to 9 × 0.8² = 5.76. Overshooting the optimum and increasing loss are different events.

### 4.2 Two weights and the geometry of a valley

For L(x,y) = x² + 10y², the gradient is (2x, 20y). A contour is a set of points with equal loss. Here the contours are ellipses centered at (0, 0). The gradient is perpendicular to a contour wherever the gradient is nonzero. In one update x is multiplied by 1 − 2η and y by 1 − 20η. At η = 0.09 and (x,y) = (−3,1), the first gradient is (−6,20).

```math
x_1=-3-0.09(-6)=-2.46,\qquad
y_1=1-0.09(20)=-0.8.
```

The x coordinate keeps its sign, while y alternates. After eight updates x = −3(0.82)⁸ ≈ −0.613 and y = (−0.8)⁸ ≈ 0.168. With η = 0.10 the y multiplier is −1 and the loss cannot approach zero from this start.

**Convexity.** On a convex surface, the straight line segment joining any two points of the graph lies on or above the graph along that segment. Every local minimum is global, and several points may share it. A non-convex surface may have local minima, plateaus and saddle points. A two-dimensional slice of a network's loss reveals only two chosen directions.

**Saddle point.** For S(x,y) = x² − y² the gradient is (2x, −2y). At the origin it is zero. Moving to (0.01, 0) raises the loss to 0.0001. Moving to (0, 0.01) lowers it to −0.0001. From a cold start at exactly zero all four deterministic updates remain stationary. From (0.01, 0.01), plain GD with η = 0.01 multiplies y by 1.02 each step, so y₂₀₀ = 0.01 × 1.02²⁰ ≈ 0.524849. This function has no finite minimum. Escape from a neighborhood measures movement only.

### 4.3 Momentum, RMSprop and Adam

Use t = 1 for the first update and gₜ for the gradient computed at wₜ₋₁. All memories start at zero. Products, squares, square roots and divisions involving vectors below act coordinate by coordinate.

**Momentum** maintains a velocity u. The memory coefficient β lies between 0 inclusive and 1 exclusive.

```math
u_t=\beta u_{t-1}+g_t,\qquad w_t=w_{t-1}-\eta u_t.
```

With w₀ = 2, β = 0.9, η = 0.1 and supplied gradients 4 then 2, the velocities are 4 and 0.9 × 4 + 2 = 5.6. The weights are 2 − 0.4 = 1.6 and 1.6 − 0.56 = 1.04. An opposing gradient of −4 on the second update would instead produce −0.4. Momentum reinforces persistent directions and may continue moving after the gradient changes sign.

**RMSprop** maintains a moving average v of squared gradients. The decay ρ controls memory and ε is a small positive number that protects the division.

```math
v_t=\rho v_{t-1}+(1-\rho)g_t^2,\qquad
w_t=w_{t-1}-\eta\frac{g_t}{\sqrt{v_t}+\epsilon}.
```

For g = (2, −20), ρ = 0.99 and η = 0.01, the first v is (0.04, 4). Square roots give (0.2, 2). Ignoring the tiny ε for this hand calculation, the scaled directions are (10, −10), so the displacement is (−0.1, 0.1). A raw gradient ten times larger produced the same initial displacement magnitude. This version uses no momentum, places ε outside the square root and uses an uncentered second moment.

**Adam** tracks a signed first moment m and an uncentered second moment v. The latter averages g². Variance would also subtract the square of the mean. For the lab β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸.

```math
\begin{aligned}
m_t &= \beta_1 m_{t-1}+(1-\beta_1)g_t\\
v_t &= \beta_2 v_{t-1}+(1-\beta_2)g_t^2\\
\hat m_t &= m_t/(1-\beta_1^t),\quad
\hat v_t = v_t/(1-\beta_2^t)\\
w_t &= w_{t-1}-\eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\end{aligned}
```

The hats denote bias-corrected estimates. For a constant gradient g the first three signed averages are (1−β)g, (1−β)(1+β)g and (1−β)(1+β+β²)g. Multiplying out the last coefficient gives 1−β³. In general the observed coefficients sum to 1−βᵗ because the initial memory was zero. Dividing by this sum corrects the starting bias. The same reasoning applies to squared gradients.

For the first gradient 4, m₁ = 0.1 × 4 = 0.4 and v₁ = 0.001 × 16 = 0.016. Correction gives 0.4/0.1 = 4 and 0.016/0.001 = 16. The update from weight 2 at rate 0.1 is approximately 2 − 0.1 × 4/4 = 1.9. The next gradient 2 gives m₂ = 0.9 × 0.4 + 0.1 × 2 = 0.56 and v₂ = 0.999 × 0.016 + 0.001 × 4 = 0.019984.

### 4.4 The curved benchmark

The [course benchmark](https://aiengineeringfromscratch.com/learn/math-foundations/optimization) is Rosenbrock's function. Both terms are squares, so zero is the lowest possible loss. This requires x = 1 and y = x² = 1. The factor 100 makes leaving the curved region near y = x² costly.

```math
\begin{aligned}
r &= y-x^2,\quad L=(1-x)^2+100r^2\\
\frac{\partial L}{\partial y}&=200r\\
\frac{\partial L}{\partial x}&=2(x-1)+200r(-2x).
\end{aligned}
```

The −2x comes from differentiating r with respect to x. At (−1,1), r = 0, loss = 4 and gradient = (−4,0). With rate 0.0005, GD produces (−0.998,1). The new residual is 1 − 0.996004 = 0.003996, so the next y derivative is 0.7992 despite being zero initially.

### 4.5 Learn the previous lesson's success rate

[Lesson 07](../07-bayes-theorem/README.md) found the maximum likelihood estimate 7/10 from seven successes and three failures. Here we learn one unconstrained real number z, called a logit. The sigmoid p = 1/(1 + exp(−z)) maps it to a valid success probability. Let q be the observed fraction of successes in the current batch. The mean negative log-likelihood simplifies to

```math
\begin{aligned}
L(z)&=-q\ln p-(1-q)\ln(1-p)\\
&=\ln(1+e^z)-qz,\\
L'(z)&=\frac{e^z}{1+e^z}-q=p-q.
\end{aligned}
```

The second line follows from ln p = z − ln(1 + exp z) and ln(1 − p) = −ln(1 + exp z). For numerical stability the program evaluates ln(1 + exp z) as max(z, 0) + ln(1 + exp(−|z|)). At z = 0 the full gradient is 0.5 − 0.7 = −0.2. A rate of 0.5 gives z₁ = 0.1 and p₁ ≈ 0.52498. A single failure at the same starting point instead gives gradient +0.5. The first move would be in the opposite direction. The full gradient vanishes at z = ln(7/3), corresponding to p = 0.7.

## 5. Visualization

![Two Adam runs initially coincide. Fixed-rate Adam later spikes above the threshold while the decayed run stays below it.](outputs/adam-loss.svg)

[figure.py](figure.py) plots the start and the maximum loss in each consecutive block of ten updates. Each block appears at its ending step. A peak survives this aggregation even if the loss recovers quickly. Equal vertical distances show equal ratios. The dotted reference is 10⁻⁴. The measurement code checks every update, including the ones between plotted positions.

## 6. Build from scratch

The core uses Python's standard library. [optimizers.py](optimizers.py) represents each training state with the weights, number of completed steps and up to two memory buffers. A rule returns a new state.

```python
from experiments import START, rosenbrock
from optimizers import State, gd

state = State(START)
loss, gradient = rosenbrock(state.weights)
next_state = gd(state, gradient, 0.0005)
print(loss, gradient, next_state.weights)
```

```text
4.0 (-4.0, 0.0) (-0.998, 1.0)
```

[experiments.py](experiments.py) separates the objective, the update rule and the schedule. The runner evaluates the initial point, computes a direction from its gradient, records the resulting weights and loss, and repeats. Each new experiment starts with fresh memory.

### Rate schedules

Let k be the number of completed updates before the next step, beginning at zero. The first rate therefore has index 0. Let η₀ be the peak rate, K = 4,999 the final index, and W = 250 the number of warmup updates. Schedules here use update counts. An epoch-based schedule has a different clock.

| Schedule | Rate at index k |
|---|---|
| Constant | η₀ |
| Step decay | η₀ × 0.5 raised to the number of complete 1,000-update blocks |
| Exponential | η₀ × 0.999ᵏ |
| Cosine | η₀(1 + cos(πk/K))/2, ending at zero |
| Warmup with cosine decay | η₀(k+1)/W through index W−1, then a cosine down to zero over the remaining updates |

At peak 0.001 the exponential rate after 1,000 updates is 0.001 × 0.999¹⁰⁰⁰ ≈ 0.000367695. At peak 0.01 the step schedule uses 0.01 for the first 1,000 updates, then 0.005, 0.0025, 0.00125 and 0.000625 for equally sized blocks.

## 7. Code explanation

- **State.** A frozen dataclass with tuples provides value snapshots similar to a Java record with immutable components. A Java record holding an array still permits mutation through the array. With mutable arrays, copy the values retained in a trace.
- **Validation.** `zip(..., strict=True)` protects against silently dropping a coordinate. Rates are finite and nonnegative. A zero rate freezes the weights for that step while the optimizer clock and memory still advance. Starting a new method requires a fresh state.
- **Memory.** Momentum stores the velocity. RMSprop stores only the square average. Adam needs both moments and the step count, including when resuming from a checkpoint. Resetting its counter changes bias correction.
- **Safety.** For Rosenbrock, the runner stops an attempted update when the loss exceeds 10¹⁰, the computation overflows or a value becomes nonfinite. The trace preserves the attempted index separately from the last accepted point. Parameter errors propagate. The saddle experiment disables the positive loss limit and retains finite checks.
- **Measurement.** Step zero is the starting point. The two threshold columns report the first strictly lower loss. `Stay` is the first index of the uninterrupted final stretch below 10⁻⁴ through step 5,000. It is a retrospective measure, with no guarantee about future steps. A dash means the condition was never met. `Rises` counts increases in the same objective relative to the preceding point.

For d parameters every rule does O(d) arithmetic per step, excluding the gradient calculation. GD has no persistent optimizer buffer, momentum and RMSprop each retain d extra scalars, and Adam retains 2d plus its counter. This Python implementation allocates new tuples. Keeping all T updates takes O(Td) space. Recording periodic metrics and checkpoints avoids retaining an entire model trajectory.

## 8. Execution

Run in Windows PowerShell from the learning project root. The second command for the application disables site packages.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\08-optimization'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -m unittest discover -s $lab -v
```

Observed default output

```text
Rosenbrock | start (-1, 1) | loss 4 | 5000 updates
Method              Final loss   <1e-2   <1e-4    Stay  Rises
GD 0.0005           4.0834e-02       -       -       -      0
Momentum 0.0001     3.5568e-03    3866       -       -      0
RMSprop 0.001       2.4709e-04    2414       -       -    423
Adam 0.01           2.0370e-10     437     767    4850    817
Adam step decay     8.8168e-26     437     767     767      0
Seven successes in ten | 80 epochs | learning rate 0.5
Batch 10 | updates  80 | p 0.699979 | full loss 0.610864 | rises 0
Batch  2 | updates 400 | p 0.702297 | full loss 0.610877 | rises 212
Batch  1 | updates 800 | p 0.719322 | full loss 0.611776 | rises 452
```

### What changed

- **Adam at a fixed rate.** The loss at update 1,500 was about 9.14 × 10⁻¹². At 2,133 it was about 0.00635. A low value at a single checkpoint can be misleading. Halving the learning rate every 1,000 updates preserved the initial trajectory and prevented later threshold crossings in this run.
- **Plain GD.** Of the five rates tried, 0.001 was the largest that finished below 0.01. None reached 0.0001 in 5,000 updates. Rates 0.005 and 0.01 triggered the guard on attempts 7 and 5. These measurements describe this starting point and budget.
- **Momentum sweep.** With η = 0.0001, β = 0.99 first crossed 0.0001 at update 278 and stayed below it from update 1,103. It recorded 930 increases. The other tested coefficients 0, 0.5 and 0.9 did not reach that threshold. This setting crossed earlier than the chosen Adam configuration.
- **Batch size.** The three likelihood fits each processed 800 training examples, counting repetitions. Batch sizes 10, 2 and 1 produced 80, 400 and 800 updates. After each update the program evaluated the mean loss on all ten examples. The final probability from a single shuffled run is sensitive to order, step size and stopping time.

### Schedule comparison

| Rule | GD final loss, peak 0.001 | Adam final loss, peak 0.01 | First sustained Adam step below 10⁻⁴ |
|---|---:|---:|---:|
| Constant | 0.0036271 | 2.0370e-10 | 4,850 |
| Step | 0.080458 | 8.8168e-26 | 767 |
| Exponential | 0.41340 | 1.0686e-09 | 1,222 |
| Cosine | 0.040823 | 1.7749e-30 | 781 |
| Warmup + cosine | 0.040822 | 3.4624e-29 | 932 |

The schedule that stabilized Adam reduced progress for GD during the same budget. These are example configurations with different learning rates. Cost per step, training loss and performance on unseen data are separate comparisons. The [course implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/08-optimization/code/optimizers.py) and this lab agree on Adam's first crossing at 767. The reference divides after multiplying by the rate, while this lab scales the normalized direction. Changing the order of floating-point operations can change the late trajectory.

All 38 standard-library checks passed. [Update tests](tests/test_optimizers.py) cover memory, zero gradients, bias correction, invalid arguments and zero rates. [Experiment tests](tests/test_experiments.py) check gradients by centered differences, divergence guards, schedule boundaries, threshold semantics, shuffled batches and the analytical optimum.

## 9. Production approach

[compare.py](compare.py) uses the optional CPU dependency in [requirements.txt](requirements.txt). Install only when missing.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\compare.py"
```

```text
PyTorch 2.15.0+cpu | CPU float64
GD        | 100 updates | max weight gap 0.00e+00
Momentum  | 100 updates | max weight gap 0.00e+00
RMSprop   | 100 updates | max weight gap 0.00e+00
Adam      | 100 updates | max weight gap 1.11e-16
Binary loss and derivative matched at six logits.
Step, exponential and cosine schedules matched at 5000 rates each.
```

The comparison runs independent trajectories for the first 100 Rosenbrock updates per method, checking losses, gradients and weights. PyTorch autograd supplies its gradients. Schedule checks separately compare the rates used before each of 5,000 updates. The warmup combination has local endpoint tests. No framework comparison of the entire 5,000-step trajectories is claimed.

A typical [PyTorch optimization loop](https://docs.pytorch.org/docs/stable/optim.html) clears accumulated gradients, computes the loss, calls `backward()`, applies `optimizer.step()`, then advances an update-based scheduler. Keep a single optimizer instance throughout a run. Save the model, optimizer, scheduler, global step and relevant random states together for reproducible resumption.

The [RMSprop comparison](https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html) uses the uncentered form with no momentum. AdamW, a common choice in transformer training, decouples weight decay from adaptive scaling. This lab uses plain Adam without weight decay. Check learning curves, finite inputs and gradient scales before drawing conclusions about performance.

## 10. Real-world applications

- **Training a classifier.** Use a known optimum or a tiny training set to check that the loop can learn. Check validation loss separately. A small training loss cannot establish generalization.
- **Tuning under a compute budget.** Record the batch size, examples processed, update count, elapsed time and cost of optimizer memory. Match the metric to the decision.
- **Operating a Java service.** A prediction service generally needs the trained parameters, input transformation and output contract. A training job additionally needs optimizer state to resume. Track the checkpoint and evaluate the exported model before promotion.

[Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/optimization) · [Reference optimizer guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/08-optimization/outputs/prompt-optimizer-guide.md)

[Previous · Bayes' Theorem & Statistical Thinking](../07-bayes-theorem/README.md) · [Next · Information Theory — Entropy, KL Divergence](../09-information-theory/README.md)
