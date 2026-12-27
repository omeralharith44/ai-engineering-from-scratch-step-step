# Phase 01 | Math Foundations exam

**100 points** · First attempt pending · No grade assigned

[Answer sheet](attempt.md) · [Project data](data/telemetry.csv) · [Roadmap](../../ROADMAP.md#phase-01)

Use the answer sheet or submit an equivalent document with the same identifiers. Include source files for F and G, relative run commands, observed output and your reasoning. Keep the supplied data unchanged. All measurements are synthetic. The automated tests in the labs are separate from this assessment.

Use natural logarithms unless stated otherwise. Show intermediate work in Section C. Exact expressions or decimals rounded to four significant digits are acceptable. State assumptions when a result depends on them. You may use a calculator to verify arithmetic.

| Section | Focus | Points |
| --- | --- | ---: |
| A | Theory | 10 |
| B | Conceptual understanding | 12 |
| C | Mathematics | 20 |
| D | Code reading and analysis | 10 |
| E | Debugging | 12 |
| F | Applied programming | 12 |
| G | Practical project | 24 |
| **Total** | | **100** |

## A. Theory (10 points)

Each item awards one point for the definition and one for a precise implication or example.

**A1 (2 points)** Define linear independence. Describe how dependence among input columns affects identifiability in an exact fit.

**A2 (2 points)** Define an eigenvector and its eigenvalue. Explain one difference between an eigenvalue and a singular value for a real square matrix.

**A3 (2 points)** Define a convex objective on a convex set. Explain what convexity implies about local minima and what is required for a uniqueness guarantee.

**A4 (2 points)** Define conditional independence given a class. Describe a plausible violation in an incident classifier.

**A5 (2 points)** Define a stationary distribution of a finite Markov chain. Give a chain for which stationarity alone is insufficient to guarantee convergence from a specified start.

## B. Conceptual understanding (12 points)

Each item awards one point for the decision, one for a reason grounded in the mathematics and one for a concrete diagnostic.

**B1 (3 points)** A search index stores vectors for which magnitude reflects traffic. A new requirement prioritizes directional similarity alone. Choose a score, describe how to handle degenerate vectors and design a test using a rescaled candidate.

**B2 (3 points)** The first principal component explains 98% of variance but discards a rare fault. A two-dimensional t-SNE map appears to separate it. Decide what evidence you need before choosing a representation. Include one comparison with UMAP and a check on new data.

**B3 (3 points)** A latency experiment runs two versions on the same workloads. A few workloads dominate the variance. Choose an uncertainty estimate for the average saving, specify the sampling unit and explain how a practical improvement threshold affects the release decision.

**B4 (3 points)** A sampler accepts 97% of proposals but one of two well-separated modes is absent. Decide whether the reported mean is credible. Give a mechanism for this observation and a diagnostic that distinguishes local movement from global exploration.

## C. Mathematics (20 points)

Each item has two parts worth two points each. A correct method earns partial credit when subsequent arithmetic is wrong.

**C1 (4 points)** Let A have rows (2, 1) and (1, 2), and b = (8, 7). First solve Ax = b by elimination. Then find the eigenvalue along (1, -1) and the result of applying A three times to that direction vector.

**C2 (4 points)** For L(w,b) = ((2w + b - 4)² + (w + b - 1)²)/2, find both partial derivatives at (1, 0). Make one simultaneous gradient descent update with learning rate 0.1 and calculate the new loss.

**C3 (4 points)** A rare route handles 8% of requests. Failure probabilities on that route and all other routes are 0.15 and 0.02 respectively. Find the overall failure probability. Then find the probability that a failed call used the rare route.

**C4 (4 points)** Actual event frequencies are p = (0.6, 0.4) and a model predicts q = (0.8, 0.2). Compute H(p) and H(p,q) in nats. Compute KL(p ‖ q) and explain the effect on total expected log loss across 500 such observations.

**C5 (4 points)** For x = (0, 1, 0, -1) sampled at 12 Hz, use the unscaled forward DFT with a negative exponent to compute X[1] in rectangular form and its magnitude. For a one-sample circular delay, compute the new X[1] and state the physical frequency of bin 1.

## D. Code reading and analysis (10 points)

**D1 (5 points)** Read the following PyTorch code. Trace the shapes of `b` and `c` and state which input elements contribute to `c[1]` (2 points). Predict the contents of `c` and `a.grad`, explaining how the gradient reaches `a` (3 points).

```python
import torch

a = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
b = a.transpose(0, 1)
c = (b * torch.tensor([2., -1.])).sum(dim=1)
(c[0] + 2 * c[1]).backward()
```

**D2 (5 points)** Trace `propagate` for two rounds, showing each returned vector (2 points). Explain the effect of assigning `out = values` instead, including one concrete impact on the first round (2 points). Give the runtime of one round in terms of vertices and adjacency entries (1 point).

```python
neighbors = [[1], [0, 2], [1, 3], [2]]

def propagate(values):
    out = values.copy()
    for i, links in enumerate(neighbors):
        out[i] = (values[i] + sum(values[j] for j in links)) / (1 + len(links))
    return out

values = [8.0, 0.0, 0.0, 0.0]
for _ in range(2):
    values = propagate(values)
```

## E. Debugging (12 points)

For each item, identify the fault (1 point), submit a corrected implementation (2 points) and provide a regression test that fails on the original and passes on the correction (1 point).

**E1 (4 points)** Recover a finite categorical negative log likelihood for finite scores including `[1200.0, 1198.0, -900.0]` with target index 2. The index is valid and the input is nonempty.

```python
import math

def loss(scores, target):
    weights = [math.exp(x) for x in scores]
    return -math.log(weights[target] / sum(weights))
```

**E2 (4 points)** Each row of `batch` is a single feature vector. For a NumPy array with shape (4, 4), this routine returns plausible numbers. It must add one specified bias to each feature across all examples. Cover a rectangular batch as well.

```python
def adjust(batch, feature_bias):
    return batch + feature_bias[:, None]
```

**E3 (4 points)** Each call to `move` returns a proposed scalar and an acceptance flag. A downstream time average needs exactly one observation per transition. Include a case where every proposal is rejected.

```python
def trace(initial, move, steps):
    x = initial
    states = []
    for _ in range(steps):
        proposal, accepted = move(x)
        if accepted:
            x = proposal
            states.append(x)
    return states
```

## F. Applied programming (12 points)

Use standard-library Python for the two core functions. Include deterministic tests and state time and space complexity. Each item awards three points for the algorithm, one for validation, one for tests and one for the complexity explanation.

**F1 (6 points)** Implement `project(x, direction)` for finite real vectors of equal positive length. Return the projection and residual as two lists. Reject a zero direction or invalid shapes. Test a non-unit direction and an orthogonal case, and check a reconstruction invariant.

**F2 (6 points)** Implement `forward(signal, betas, seed)` for nonempty finite real signals. For each variance β in [0, 1), make an independent Gaussian innovation per coordinate and perform the forward diffusion update. Return the final signal and the cumulative multiplier of the original signal. Use a local generator. Test a zero-variance schedule, repeatability and an invalid variance.

## G. Practical project (24 points)

Build an offline latency monitor for a Java service. Use [telemetry.csv](data/telemetry.csv), one observation per second from a synthetic service. Each row gives the sequential `tick`, a `split` label, positive `items` in a batch and observed `latency_ms`. Use the first 32 rows to fit and the final 16 to evaluate. Keep the two time segments separate for all transition counts. A reading is slow when observed latency is at least 40 ms.

Supply a runnable Python program, tests, a JSON report and a short engineering note. You may use NumPy, PyTorch or plotting libraries for verification. Implement the two-parameter least-squares fit, transition estimates and window calculations yourself. No external service or network access is needed.

**G1 (4 points)** Load the CSV using a relative path and validate types, ranges, unique consecutive ticks and split order. Include two malformed-input tests. Two points cover the loader and two cover validation with tests.

**G2 (4 points)** Fit `latency_ms = intercept + slope × items` on training data by minimizing squared residuals. Give the equations and fitted coefficients with units (2 points). Report validation RMSE and compare it with a constant training-mean baseline using the same rows (2 points).

**G3 (4 points)** For the ordered validation residuals, subtract their mean and compute the one-sided DFT magnitudes. State your scaling, the largest nonzero-frequency bin, and its frequency in Hz (2 points). Show one hand check or independent numerical check and discuss a limitation of the short record (2 points).

**G4 (4 points)** From training data estimate a two-state transition matrix in order `[fast, slow]` and report the row counts (2 points). Find a stationary probability vector and check its residual and normalization (2 points). Describe your policy for a missing source state.

**G5 (4 points)** At stationarity, predict the chance of three slow readings in a specified window under the fitted chain and an independent model with the same marginal (2 points). Report the observed proportion over all overlapping validation windows and discuss uncertainty and alert policy (2 points).

**G6 (4 points)** Supply a deterministic run command, an example JSON report with explicit units and a description of how Java would validate its fields (2 points). Add at least two numerical regression tests beyond G1 including one that detects leakage from validation into fitting. Give one release recommendation with a limitation supported by your results (2 points).

## Submission and grading

Submit the written responses, program files, tests and project report together. Include any dependencies and the exact commands used. A grader can award method credit for correct steps even if a later result is wrong. An internally consistent follow-up calculation can earn credit after an earlier arithmetic slip. The seven section totals sum to 100. Grading and solutions follow the first submitted attempt.
