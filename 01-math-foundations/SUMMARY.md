# Math Foundations | Phase 01

[Course map](../ROADMAP.md#phase-01) · [PDF edition](SUMMARY.pdf) · [Phase exam](exam/README.md)

Use each worked example to connect a calculation to an engineering decision. The figures come from the local labs. Each lab includes the full implementation, tests and source notes.

## 01 - Linear Algebra Intuition

A feature vector lists measurements in a chosen basis. A linear combination adds scaled vectors. The set of possible results is their span. Independent basis vectors make coordinates unique, and rank counts the independent directions available. Length measures size. Cosine removes the effect of size when the angle is what matters.

`cos θ = (x · y) / (‖x‖ ‖y‖)     projᵤ(x) = (x · u)u`

### Separating direction from size

For x = (3, 4), length is √(9 + 16) = 5. The unit vector is (0.6, 0.8). Project x onto the unit axis u = (1, 0). The result is (3, 0), leaving (0, 4). Its dot product with u is zero. Gram-Schmidt repeats this subtraction against earlier orthonormal directions, then normalizes the remainder.

![The projection onto the retry axis is (3, 0). Tilting the line to equal counts moves it to (3.5, 3.5).](01-linear-algebra-intuition/outputs/projections.svg)

**Engineering check** · Scaling a stored vector by ten multiplies its dot score by ten and leaves cosine unchanged. Define a policy for zero vectors before indexing them.

[Open lab 01](01-linear-algebra-intuition/README.md)

## 02 - Vectors, Matrices & Operations

A matrix records where basis directions go. Multiplication combines columns or, equivalently, takes a dot product per output row. Elementwise multiplication preserves separate coordinates. The transpose exchanges row and column roles. An affine layer adds an output bias before applying a nonlinear activation.

`Y = X Wᵀ + b       det([[a,b],[c,d]]) = ad - bc`

### Following one example through a batch

Use x = (3, 4) with rows (1, 1) and (2, -1) of W. The two sums are 7 and 2. Add b = (-5, -3) to get (2, -1). ReLU clips negatives, giving (2, 0). The determinant is -1 - 2 = -3, so W reverses orientation and triples area. W has an inverse. Clipping can still discard information.

![The unit square, its image under W, and its image under a singular matrix](02-vectors-matrices-operations/outputs/area.svg)

**Engineering check** · With B examples and D inputs, multiply B × D by D × H. Bias length H belongs to outputs. Shuffle the rows to catch a bias accidentally attached to batch positions.

[Open lab 02](02-vectors-matrices-operations/README.md)

## 03 - Matrix Transformations & Eigenvalues

Rotations preserve lengths. A reflection reverses orientation. A shear can change angles while preserving area. Composition acts from right to left on column vectors. An eigenvector v is a nonzero direction sent to a scalar multiple of itself. Its eigenvalue λ controls growth, shrinkage or a sign change.

`Av = λv       det(A - λI) = 0       Aⁿv = λⁿv`

### Order leaves a geometric trace

Double the horizontal coordinate of (2, 1) and halve the vertical one. The point becomes (4, 0.5). A quarter turn counterclockwise sends it to (-0.5, 4). Rotate first and scale second to get (-2, 1). Both maps have determinant one. Three applications of the scaling alone multiply the axes by 8 and 0.125.

![Two rectangles of area two with different transformed corners](03-matrix-transformations/outputs/order.svg)

**Engineering check** · A real symmetric matrix has an orthonormal eigenbasis. A general matrix may lack enough independent eigenvectors. A planar quarter turn has no real eigenvector.

[Open lab 03](03-matrix-transformations/README.md)

## 04 - Derivatives & Gradients

A derivative measures the local change in output per small change in input. A partial derivative freezes other inputs. The gradient stacks partial derivatives of a scalar loss. The Jacobian stacks gradients for multiple outputs. The Hessian measures how the gradient itself changes.

`ŷ = wx + b       L = (ŷ - y)²       ∂L/∂w = 2(ŷ - y)x`

### One update on a timing estimate

Take x = 2, y = 5, w = 1 and b = 0. The prediction is 2 and the error is -3, giving loss 9. The weight gradient is 2 × (-3) × 2 = -12. The bias gradient is -6. Subtract 0.05 times each gradient. The new pair (1.6, 0.3) predicts 3.5 with loss 2.25.

![Gradient descent on equal-loss contours for the fitted line](04-calculus-for-ml/outputs/descent.svg)

**Engineering check** · Average batch gradients when the objective is a mean. Compare the derivative to a centered difference at several step sizes away from corners such as the ReLU kink.

[Open lab 04](04-calculus-for-ml/README.md)

## 05 - Chain Rule & Automatic Differentiation

A computational graph stores intermediate values and local derivatives. Forward mode propagates sensitivity to an input. Reverse mode starts with sensitivity one at a scalar loss and visits operations in reverse dependency order. Each outgoing use of a shared value contributes to its gradient.

`dy/dx = (dy/du)(du/dx)       y = u² + u,  u = 2x`

### Adding two paths back to a weight

At x = 3 the forward values are u = 6 and y = 42. The square sends back 12. The direct addition sends back 1. Add them to get 13 at u, then multiply by 2 to get 26 at x. Overwriting an earlier contribution would miss a path. This same rule handles a shared neuron weight used by several rows.

![Sign regions after zero, twenty and one hundred updates](05-chain-rule-and-autodiff/outputs/xor.svg)

**Engineering check** · Clear gradients between independent updates. Keep both incoming edges for a repeated operand. A hidden nonlinear layer can form the separate regions needed for XOR.

[Open lab 05](05-chain-rule-and-autodiff/README.md)

## 06 - Probability & Distributions

A joint probability counts two events together. Marginalization adds across disjoint branches. Conditioning restricts the denominator to cases where the condition holds. For continuous measurements, probability is area under a density. The cumulative distribution gives the probability up to a threshold.

`P(A,B) = P(A | B)P(B)       Var(X) = E[X²] - E[X]²`

### Separating cache misses and hits

Of 100 calls, 20 miss the cache. Ten misses and four hits are slow. The overall slow fraction is (10 + 4)/100 = 0.14. Given a miss it is 10/20 = 0.50. For a slow indicator X, squaring leaves 0 or 1 unchanged. Variance is 0.14 - 0.14² = 0.1204.

![Four histograms on the same scale. The center remains near one half as batch size grows and the distribution of means narrows.](06-probability-and-distributions/outputs/means.svg)

**Engineering check** · One flag is Bernoulli. A count over independent trials at a common rate is binomial. The standard deviation of an independent sample mean falls as 1/√n. Consecutive delays may violate independence.

[Open lab 06](06-probability-and-distributions/README.md)

## 07 - Bayes' Theorem & Statistical Thinking

Start with a prior probability of a cause. Multiply by the likelihood of the observed evidence under that cause. Add the matching joint probabilities over all causes to get the evidence. Normalization gives the posterior, which can serve as the prior for a later observation.

`P(M | S) = P(S | M)P(M) / P(S)`

### Diagnosing a slow request

Using the previous table, P(miss and slow) is 0.50 × 0.20 = 0.10. Add the 0.05 × 0.80 = 0.04 contribution from hits. Among slow calls the miss probability is 0.10/0.14 = 71.43%. With a 1% miss prior and unchanged likelihoods it falls to 0.005/0.0545 = 9.17%.

![The prior peaks at one half and the posterior peaks at two thirds after seven successes and three failures.](07-bayes-theorem/outputs/rate-update.svg)

**Engineering check** · For a rate with a Beta(2, 2) prior, seven successes and three failures give Beta(9, 5). Naive Bayes combines evidence under conditional independence. Correlated signals can create overconfidence.

[Open lab 07](07-bayes-theorem/README.md)

## 08 - Optimization & Gradient Descent

Gradient descent subtracts a scaled slope. Full batches use all rows. Random mini-batches trade work per step for noisy estimates. Momentum carries a running direction. RMSprop rescales by recent squared gradients. Adam combines first and second moments and corrects their initialization bias.

`L(w) = aw²/2       w_next = (1 - ηa)w       a > 0`

### Locating the stability boundary

Take curvature a = 4 and start at w = 2. With learning rate η = 0.1 the multiplier is 0.6, so the next weights are 1.2 and 0.72. With η = 0.5 the multiplier is -1. The sign alternates forever. Shrinkage requires the multiplier magnitude below one, giving 0 < η < 2/a.

![Two Adam runs initially coincide. Fixed-rate Adam later spikes above the threshold while the decayed run stays below it.](08-optimization/outputs/adam-loss.svg)

**Engineering check** · Steep directions restrict a shared step size. Track the loss after the first threshold crossing. The lab shows that an optimizer can leave a low-loss region after reaching it.

[Open lab 08](08-optimization/README.md)

## 09 - Information Theory

Surprise is negative log probability. Its average under the true law p is entropy H(p). Scoring predictions q on those same outcomes gives cross-entropy. The excess is KL divergence in a specific direction. Natural logarithms measure nats. Base two measures bits.

`H(p,q) = -Σ pᵢ log qᵢ = H(p) + KL(p ‖ q)`

### The cost of overconfidence

For a binary rate p = 0.7 the best constant forecast has loss -0.7 ln(0.7) - 0.3 ln(0.3) ≈ 0.611 nats. Predicting 0.9 raises the loss to 0.765. The excess is about 0.154 nats per observation. Perplexity exponentiates the mean loss in nats.

![Mean cross-entropy against predicted success probability, with the entropy minimum at 70 percent and the excess cost at 90 percent](09-information-theory/outputs/loss-curve.svg)

**Engineering check** · Mutual information measures the average reduction in uncertainty after observing a feature. A prediction of zero on an event with positive probability produces infinite log loss. Compute log probabilities directly from logits.

[Open lab 09](09-information-theory/README.md)

## 10 - Dimensionality Reduction

Center features by subtracting training means. PCA selects orthogonal eigenvectors of the sample covariance, ranked by variance. The score of a row along a unit direction is its projection. Keeping fewer directions gives a linear reconstruction with the smallest squared error for that dimension.

`C = XᵀX / (n - 1)       scores = XV       X̂ = scores Vᵀ`

### What a high variance share can hide

For centered data X with covariance eigenvalues 99 and 1, one component explains 99/(99 + 1) = 99% of variance. If routing depends on the sign along the second direction, this compression can erase the entire routing signal. A kernel can capture nonlinear structure such as concentric rings.

![A line overlaps both rings while the first RBF score at gamma 0.5 separates their ranges](10-dimensionality-reduction/outputs/rings.png)

**Engineering check** · t-SNE compares neighborhood probabilities with KL divergence. UMAP builds a weighted neighbor graph. Check neighbor retention, scaling and sensitivity to seeds. The apparent distance between plotted clusters can be misleading.

[Open lab 10](10-dimensionality-reduction/README.md)

## 11 - Singular Value Decomposition

SVD factors even a rectangular matrix into orthonormal input directions, nonnegative stretches and orthonormal output directions. Each singular value adds one rank-one layer. The right singular vectors of centered data give PCA axes. Squared singular values measure energy.

`A = UΣVᵀ       ‖A - Aₖ‖²_F = Σ beyond k of σᵢ²`

### Choosing a rank with an error budget

Suppose the singular values are 4 and 3. Total energy is 16 + 9 = 25. Keeping one direction preserves 16/25 = 64% and leaves Frobenius error √9 = 3. A rank-k representation of an m × n matrix stores k(m + n + 1) numbers when the singular values are kept separately.

![A point on a unit circle moves through a basis change, anisotropic scaling and an output basis change](11-singular-value-decomposition/outputs/geometry.png)

**Engineering check** · Compare actual bytes before claiming compression. In a pseudoinverse, reciprocals amplify errors along weak directions. Set a cutoff based on precision and scale. Missing ratings need an explicit observation mask.

[Open lab 11](11-singular-value-decomposition/README.md)

## 12 - Tensor Operations

A tensor has axes with meaning. Shape names the size of each axis. A strided view uses an offset and a stride per axis to locate values in shared storage. A permutation reorders axes. Reshaping may require a copy when the new strides cannot describe the old layout.

`address = offset + Σ indexᵢ × strideᵢ`

### The same value through two views

A contiguous 2 × 3 buffer has strides (3, 1) in elements. Index (1, 2) points to 1 × 3 + 2 × 1 = 5. Its transpose has shape 3 × 2 and strides (1, 3). Index (2, 1) still points to 5. No value moved. A reduction sums or averages over chosen axes.

![A highlighted input becomes 900 when scaled by width and 90 when scaled by channel](12-tensor-operations/outputs/channels.png)

**Engineering check** · Broadcasting aligns from the right. With batch, channel, height and width axes, use (1, C, 1, 1) for channel scales. A bare length C silently scales width when W = C. Use named index equations for contractions.

[Open lab 12](12-tensor-operations/README.md)

## 13 - Numerical Stability

Floating-point formats divide bits between sign, exponent and fraction. Spacing grows with magnitude. A small increment can disappear and subtracting close rounded values can destroy useful digits. A finite output alone gives no assurance of accuracy.

`m = max(z)       log Σ exp(zᵢ) = m + log Σ exp(zᵢ - m)`

### Keeping the gap between large scores

With logits (1000, 999), subtract 1000 before exponentiating. The weights become 1 and 0.367879. Divide by 1.367879 to get approximately (0.731059, 0.268941). For the first target the loss is log(1 + exp(-1)) ≈ 0.313262. Compute this shifted loss before adding any large offset back.

![The centered estimate improves and then loses accuracy as its step shrinks](13-numerical-stability/outputs/gradient-check.png)

**Engineering check** · Use log1p and expm1 near zero. Test normalization and invariance to a common shift. Higher precision accumulation and loss scaling can preserve small updates. Sweep the step size when checking a derivative.

[Open lab 13](13-numerical-stability/README.md)

## 14 - Norms & Distances

A norm measures size. Applying one to x - y gives distance. L1 adds absolute discrepancies, L2 measures straight-line displacement and the maximum norm focuses on the largest coordinate. Cosine compares directions. Mahalanobis distance accounts for scale and covariance.

`‖x - y‖² = 2 - 2 cos θ       for unit vectors x and y`

### Changing the nearest neighbor

For offsets A = (3, 0) and B = (2, 2), L1 gives 3 and 4, so A wins. L2 gives 3 and √8 ≈ 2.83, so B wins. Normalizing nonzero vectors aligns rankings by cosine, dot product and Euclidean distance. It removes magnitude information.

![Fit contours meet the L1 diamond at a zero second weight and the squared L2 circle at a nonzero second weight.](14-norms-and-distances/outputs/regularization.png)

**Engineering check** · For tags, compare intersection with union using Jaccard similarity. MinHash estimates that overlap. Sequence edits and moving mass across ordered bins require different costs. L1 penalties can favor exact zeros where squared L2 shrinks weights smoothly.

[Open lab 14](14-norms-and-distances/README.md)

## 15 - Statistics for ML

Mean and standard deviation summarize center and spread. Median and interquartile range resist outliers. Sample variance divides squared deviations by n - 1 after estimating the mean. Covariance measures joint change. Correlation rescales it and can miss nonlinear relationships.

`SE = s / √n       paired t = (mean difference - target) / SE`

### Comparing the same workloads twice

Suppose four independent paired savings are 2, 4, 4 and 6 ms. Their mean is 4. Squared deviations sum to 8. The sample standard deviation is √(8/3) ≈ 1.633 and the standard error is about 0.816 ms. Against a zero target the t statistic is about 4.90 with three degrees of freedom.

![Increasing the sample size concentrates the mean near 40 milliseconds.](15-statistics-for-ml/outputs/sample-means.png)

**Engineering check** · For small samples check the difference distribution before a t interval. Bootstrap whole pairs. A p-value depends on the null model. Report effect size, interval and operational threshold together. Plan sample size for adequate power.

[Open lab 15](15-statistics-for-ml/README.md)

## 16 - Sampling Methods

Inverse sampling locates a uniform draw on a cumulative distribution. Rejection sampling uses a valid upper envelope. Importance sampling corrects draws from a proposal q by target weights. Stratification samples groups separately and restores their population shares. Independent Monte Carlo error typically falls as 1/√n for finite variance.

`w(x) = p(x) / q(x)       estimate = Σ wᵢ f(xᵢ) / n`

### Recovering a traffic mix

A replay contains equal counts of 10 ms and 110 ms calls. Production shares are 80% and 20%. The replay mean is 60 ms. Weights are 0.8/0.5 = 1.6 and 0.2/0.5 = 0.4. The corrected estimate is (1.6 × 10 + 0.4 × 110)/2 = 30 ms.

![Retained states, first 200 steps and full contrast traces for three proposal scales.](16-sampling-methods/outputs/chain-mixing.png)

**Engineering check** · Require proposal support wherever the target matters. Watch for extreme weights and correlated MCMC states. Temperature changes relative token probabilities. Top-k and top-p restrict support before renormalization. Reparameterization can expose derivatives through continuous draws.

[Open lab 16](16-sampling-methods/README.md)

## 17 - Linear Systems

A system Ax = b describes simultaneous constraints. Elimination uses pivots to remove unknowns. Rank determines whether the constraints identify a unique solution when consistent. Least squares handles conflicting observations by minimizing squared residuals. At an unconstrained optimum the residual is orthogonal to the design columns.

`r = b - Ax       Aᵀr = 0       minimize ‖r‖²`

### Separating setup cost from item cost

Assume time is c + kn for batch size n. Two timings give c + 2k = 11 and c + 5k = 20. Subtract the first row from the second. Then 3k = 9, k = 3 and c = 5. A third noisy timing can prevent an exact fit.

![The exact intersection and a least-squares line through four measurements.](17-linear-systems/outputs/batch-fit.png)

**Engineering check** · Reuse pivoted LU for repeated square solves. QR avoids squaring the condition number in least squares. Use SVD for rank issues. Cholesky and conjugate gradient exploit positive definiteness. A small residual can hide large parameter error in a poorly conditioned system.

[Open lab 17](17-linear-systems/README.md)

## 18 - Convex Optimization

On a convex domain every segment between feasible points stays feasible. A convex function lies at or below each chord. For twice differentiable functions, a positive semidefinite Hessian establishes convexity on an open convex domain. An unconstrained stationary point of a differentiable convex function is globally optimal.

`f((1 - t)x + ty) ≤ (1 - t)f(x) + tf(y)       0 ≤ t ≤ 1`

### Recognizing an active constraint

Minimize (x - 3)² subject to x ≤ 2. The unconstrained minimum is infeasible. At x = 2 the slope is -2. With constraint x - 2 ≤ 0, a multiplier of 2 balances the slope. The slack is zero, complementary slackness holds and the objective equals one.

![Quadratic chord test and the two minima of a tilted double well.](18-convex-optimization/outputs/chords.png)

**Engineering check** · KKT conditions supply a certificate for this convex problem. Matching primal and dual values bound the optimum. Newton steps use curvature. Projection restores feasibility after an update. A single failed chord disproves convexity, while sampled successes cannot prove it.

[Open lab 18](18-convex-optimization/README.md)

## 19 - Complex Numbers for AI

A complex number z = a + ib records two real coordinates, with i² = -1. Its magnitude is √(a² + b²) and its angle comes from atan2(b, a). Conjugation reverses the imaginary coordinate. Multiplication multiplies lengths and adds angles, so a unit complex factor performs a rotation.

`z = r(cos θ + i sin θ) = r exp(iθ)       z × conjugate(z) = r²`

### Following a quarter turn

Take z = 3 + 4i. Multiplication by i gives 3i + 4i² = -4 + 3i. Both lengths are five. Four successive quarter turns return to z because i⁴ = 1. The n roots of unity divide a circle into equal steps and sum to zero for n greater than one.

![Eight equally spaced roots and a twelve-step rotation.](19-complex-numbers/outputs/turns.png)

**Engineering check** · A circular delay changes phases while preserving Fourier magnitudes. Rotating two feature pairs by their own positions makes their dot product depend on the relative rotation. Phase at zero magnitude is undefined.

[Open lab 19](19-complex-numbers/README.md)

## 20 - The Fourier Transform

The discrete Fourier transform compares a signal with rotating unit waves. The coefficient at bin k records alignment in two quadratures. With the forward sum unscaled, the inverse reverses the phase sign and divides by N. The FFT reuses even and odd subproblems to reduce work from O(N²) to O(N log N).

`X[k] = Σ x[n] exp(-2πikn/N)       frequency = k fₛ / N`

### Distinguishing a tone from its mirror

For four real samples (1, 0, -1, 0), bin zero sums to zero. Bin one gets 1 + (-1)(-1) = 2. Bin three is its conjugate. At eight samples per second this is a 2 Hz cosine of amplitude 2 × 2/4 = 1. DC and the even-length Nyquist bin need no doubling.

![Comparison of four windows around a tone between bins](20-fourier-transform/outputs/windows.png)

**Engineering check** · Guard against aliasing before sampling. Windowing manages leakage and changes gain. Padding densifies the frequency grid. Pad to at least N + M - 1 for linear convolution. Short-time spectra locate changing tones.

[Open lab 20](20-fourier-transform/README.md)

## 21 - Graph Theory for ML

Nodes encode entities and edges encode relationships. Adjacency lists make sparse traversal economical. Breadth-first search finds minimum hop count with equal edge costs. Depth-first search explores reachability. Dijkstra selects the cheapest unsettled route when costs are nonnegative. For an undirected weighted graph the degree matrix D holds sums of edge weights.

`L = D - A       xᵀLx = Σ over edges wᵢⱼ(xᵢ - xⱼ)²`

### An expensive shortcut

In the relay graph the three-hop route takes 18 ms. The five-hop route takes 7 ms, saving 11 ms. For a boundary between feature values 2 and 5, one undirected edge of strength 0.5 contributes 0.5 × 3² = 4.5 to the Laplacian energy. Count each edge once.

![Two routes across the same graph with transit times on each edge](21-graph-theory/outputs/routes.png)

**Engineering check** · Zero eigenvalues count connected components for nonnegative weights. A low-frequency eigenvector can suggest a split. Aggregate messages from the previous layer synchronously. Redistribute dangling mass in PageRank. Distinguish transit cost from connection strength.

[Open lab 21](21-graph-theory/README.md)

## 22 - Stochastic Processes

A process links random variables across time. A Markov state contains the information needed for the next transition under the model. With row distributions, p advances to pP. A stationary law stays fixed. Periodic paths may keep oscillating. Total variation measures the largest event probability gap.

`πP = π       P(four slow readings) = π_s × P_ss³`

### Why the same rate produces different incidents

When P(slow given fast) = 0.1 and P(slow given slow) = 0.7, the next slow probability is 0.1 + 0.6q. Solving q = 0.1 + 0.6q gives q = 0.25. At equilibrium a fixed four-reading window is all slow with probability 0.25 × 0.7³ = 8.575%. Independent readings give 0.390625%.

![Slow readings cluster differently and the two initial laws converge.](22-stochastic-processes/outputs/service.png)

**Engineering check** · A unit random walk has RMS √n. Brownian increments scale as √h. Langevin adds drift. Metropolis keeps rejected states. Annealing cools for optimization. In forward diffusion multiply retention factors before taking the square root to get signal gain.

[Open lab 22](22-stochastic-processes/README.md)

## Bringing the phase together

### Representation

For a Java service, record the input unit, order of features, shape and missing-value policy. Fit centering or projection on the training partition. Check that converting time units does not silently change a retrieval policy.

### Numerical contract

Store the score transform and precision with the model. Test a single row, a reordered batch and extreme values. Compare a small example against a transparent implementation before relying on accelerated kernels.

### Uncertainty

Quantify the difference on matched workloads. Group observations by incident when dependence would make row-wise resampling optimistic. Report an interval along with the target used for a release decision.

### Time and context

Keep ordered measurements before summarizing them. A spectrum helps locate periodic load. A graph identifies shared dependencies. A transition matrix estimates runs of slow responses. Each represents a different relationship.

### From a probability to an operating decision

A four-reading rule evaluated once per second creates 3,597 complete windows in 3,600 measurements. Under the stationary persistent model, the expected number of qualifying windows is 3,597 × 0.08575 ≈ 308.4. Linearity of expectation works even with overlap. These are qualifying windows. To estimate pages sent to an operator, define when the monitor resets and how it handles a continuing incident.

[Review the monitoring contract](22-stochastic-processes/outputs/process-guide.md) · [Return to the roadmap](../ROADMAP.md#phase-02)
