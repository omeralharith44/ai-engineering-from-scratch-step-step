# AI Engineering from Scratch

Hands-on Python labs for building and testing AI systems. Setup & Tooling covers reproducible experiments. Math Foundations develops the mathematics behind models. ML Fundamentals begins with a service warning learned from past examples.

[Curriculum](ROADMAP.md) · [Lab results](PROGRESS.md) · [Project guidelines](AGENTS.md)

## Setup & Tooling

Review all 13 lessons in the [Phase 00 concept guide](00-setup-and-tooling/SUMMARY.md) or open the [15-page PDF](00-setup-and-tooling/SUMMARY.pdf).

| Lab | What the program demonstrates |
|---|---|
| [01 · Dev Environment](00-setup-and-tooling/01-dev-environment/README.md) | Check the interpreter and compare one calculation across Python, NumPy and PyTorch. |
| [02 · Git & Collaboration](00-setup-and-tooling/02-git-and-collaboration/README.md) | Stage two different thresholds and review a change using three local Git repositories. |
| [03 · GPU Setup & Cloud](00-setup-and-tooling/03-gpu-setup-and-cloud/README.md) | Measure the cost of matrix multiplication, including data transfers. |
| [04 · APIs & Keys](00-setup-and-tooling/04-apis-and-keys/README.md) | Compare raw HTTP and an SDK, then catch a truncated reply that arrived with HTTP 200. |
| [05 · Jupyter Notebooks](00-setup-and-tooling/05-jupyter-notebooks/README.md) | Reproduce a stale ticket count, inspect an inline plot and compare Python with NumPy. |
| [06 · Python Environments](00-setup-and-tooling/06-python-environments/README.md) | Run one ticket filter with two NumPy versions, reproduce an API removal and verify the replacement. |
| [07 · Docker for AI](00-setup-and-tooling/07-docker-for-ai/README.md) | Run a ticket API in Linux, compare two images and verify that Qdrant storage survives container replacement. |
| [08 · Editor Setup](00-setup-and-tooling/08-editor-setup/README.md) | Check the interpreter and notebook kernel, then inspect a ticket on the decision boundary in VS Code. |
| [09 · Data Management](00-setup-and-tooling/09-data-management/README.md) | Find a missing class in validation, reproduce split membership and compare four storage formats. |
| [10 · Terminal & Shell](00-setup-and-tooling/10-terminal-and-shell/README.md) | Catch a failed process hidden by a successful pipeline, monitor a tmux session and verify a local SSH transfer. |
| [11 · Linux for AI](00-setup-and-tooling/11-linux-for-ai/README.md) | Reproduce a directory access failure, fix one permission bit and verify a ticket report over loopback. |
| [12 · Debugging & Profiling](00-setup-and-tooling/12-debugging-and-profiling/README.md) | Catch a scoring error caused by broadcasting, measure Python allocations and inspect a CPU run in TensorBoard. |
| [13 · Python for AI Engineering](00-setup-and-tooling/13-python-for-ai-engineering/README.md) | Rebuild an exhausted iterator and explain why switching time units changes a classifier's decision. |

The [Phase 00 exam](00-setup-and-tooling/exam/README.md) covers all 13 labs and includes a practical project. Its 100 points are separate from the automated tests.

## Math Foundations

[Phase 01 curriculum](ROADMAP.md#phase-01) · 22 lessons

| Lab | What the program demonstrates |
|---|---|
| [01 · Linear Algebra Intuition](01-math-foundations/01-linear-algebra-intuition/README.md) | Trace a search result that outranks an exact match, compare dot product with cosine, then build a projection, a basis and a linear layer. |
| [02 · Vectors, Matrices & Operations](01-math-foundations/02-vectors-matrices-operations/README.md) | Find a bias that changes results with batch order, build a dense layer, and trace which transformations can be reversed. |
| [03 · Matrix Transformations & Eigenvalues](01-math-foundations/03-matrix-transformations/README.md) | Catch a misplaced image annotation despite equal areas, then predict repeated updates using eigenvectors. |
| [04 · Calculus for ML — Derivatives & Gradients](01-math-foundations/04-calculus-for-ml/README.md) | Trace a weight update, catch a missing batch average and fit a line with hand-derived gradients. |
| [05 · Chain Rule & Automatic Differentiation](01-math-foundations/05-chain-rule-and-autodiff/README.md) | Build a scalar autodiff engine, trace shared gradients and train a four-neuron hidden layer on XOR. |
| [06 · Probability & Distributions](01-math-foundations/06-probability-and-distributions/README.md) | Trace slow requests through a cache, simulate batch averages and compute stable classification loss from logits. |
| [07 · Bayes' Theorem & Statistical Thinking](01-math-foundations/07-bayes-theorem/README.md) | Infer cache misses from speed, classify support tickets and quantify uncertainty in an A/B comparison. |
| [08 · Optimization — Gradient Descent Family](01-math-foundations/08-optimization/README.md) | Compare four update rules, diagnose unstable learning rates and recover a known success probability from shuffled batches. |
| [09 · Information Theory — Entropy and KL Divergence](01-math-foundations/09-information-theory/README.md) | Explain the constant predictor's loss, measure how much request size helps and score token predictions from logits. |
| [10 · Dimensionality Reduction — PCA, t-SNE, UMAP](01-math-foundations/10-dimensionality-reduction/README.md) | Find a routing signal lost by PCA, reconstruct handwritten digits and check which neighbors survive in 2D maps. |
| [11 · Singular Value Decomposition](01-math-foundations/11-singular-value-decomposition/README.md) | Recover the difference between two servers, solve a least-squares problem and measure how many bytes a low-rank image needs. |
| [12 · Tensor Operations](01-math-foundations/12-tensor-operations/README.md) | Track a value through shared views, catch a broadcast across the wrong axis and restore a grid of 48 handwritten digits. |
| [13 · Numerical Stability](01-math-foundations/13-numerical-stability/README.md) | Diagnose a finite but incorrect probability row, recover a weak gradient and measure where smaller steps hurt derivative checks. |
| [14 · Norms and Distances](01-math-foundations/14-norms-and-distances/README.md) | Retrieve six different neighbors for one incident, explain when unit vectors restore agreement and measure the error of approximate tag overlap. |
| [15 · Statistics for ML](01-math-foundations/15-statistics-for-ml/README.md) | Estimate latency savings on matched workloads, check a release target with two intervals and simulate the power of independent A/B tests. |
| [16 · Sampling Methods](01-math-foundations/16-sampling-methods/README.md) | Correct biased traffic replays, diagnose a chain that misses half the target and trace a uniform draw through token filters. |
| [17 · Linear Systems](01-math-foundations/17-linear-systems/README.md) | Infer setup and item costs, fit noisy timings and test how sensitive the solution is to a small measurement error. |
| [18 · Convex Optimization](01-math-foundations/18-convex-optimization/README.md) | Prove the batch fit is optimal, compare Newton steps with gradient descent and verify a constrained allocation using primal and dual bounds. |
| [19 · Complex Numbers for AI](01-math-foundations/19-complex-numbers/README.md) | Rotate feature pairs, recover a sampled signal and measure a delay that leaves frequency magnitudes unchanged. |
| [20 · The Fourier Transform](01-math-foundations/20-fourier-transform/README.md) | Recover two latency oscillations, compare direct and fast transforms, and locate a frequency change hidden by a whole-record magnitude plot. |
| [21 · Graph Theory for ML](01-math-foundations/21-graph-theory/README.md) | Compare hop count with transit time, find two communities using the Laplacian and follow a feature across a bridge. |
| [22 · Stochastic Processes](01-math-foundations/22-stochastic-processes/README.md) | Predict clusters of slow requests, track random paths and measure how much signal survives 100 diffusion steps. |

The [Math Foundations review](01-math-foundations/SUMMARY.md) and [24-page PDF](01-math-foundations/SUMMARY.pdf) cover all 22 lessons. The [100-point phase exam](01-math-foundations/exam/README.md) includes a latency monitoring project with synthetic measurements.

The [previous experiment](00-setup-and-tooling/13-python-for-ai-engineering/README.md) changes the units of one feature. The [incident search](01-math-foundations/01-linear-algebra-intuition/main.py) changes the length of a whole vector. The [projection diagram](01-math-foundations/01-linear-algebra-intuition/outputs/projections.svg) shows how a change in direction affects the result.

## ML Fundamentals

[Phase 02 curriculum](ROADMAP.md#phase-02) · 2 of 21 labs complete

| Lab | What the program demonstrates |
|---|---|
| [01 · What Is Machine Learning](02-ml-fundamentals/01-what-is-machine-learning/README.md) | Learn two class centers, explain a changed warning and compare the result with a queue rule, random guesses and a majority baseline. |
| [02 · Linear Regression from Scratch](02-ml-fundamentals/02-linear-regression/README.md) | Predict completion time, verify two gradient updates by hand and compare ordinary, polynomial and Ridge fits on controlled workloads. |

Follow the [six-row example](02-ml-fundamentals/01-what-is-machine-learning/examples/windows.csv) through the [decision boundary](02-ml-fundamentals/01-what-is-machine-learning/outputs/boundary.png) and [stored model](02-ml-fundamentals/01-what-is-machine-learning/outputs/six-minute-model.json). Then trace the [learning rates](02-ml-fundamentals/02-linear-regression/outputs/learning.png) and [request errors](02-ml-fundamentals/02-linear-regression/outputs/residuals.csv) in the regression lab. The [lab record](PROGRESS.md) covers 37 of 542 lessons and 1,231 distinct automated tests. The two completed phases have separate assessments.

## Quick start

Use PowerShell from the repository root on Windows with Git and Python 3.11 or newer. The pinned NumPy packages in the numerical and notebook labs require Python 3.12 or newer. The examples below use the Windows Python launcher to create a virtual environment if one does not exist. A full path to an installed Python executable also works.

```powershell
if (-not (Test-Path '.\.venv\Scripts\python.exe')) { py -3 -m venv .venv }
$python = '.\.venv\Scripts\python.exe'
& $python .\00-setup-and-tooling\01-dev-environment\main.py
```

The API lab runs independently of the GPU and numerical packages. Package installation requires access to a package index. The lab itself runs on the loopback interface with synthetic inputs and a temporary key.

```powershell
$lab = '.\00-setup-and-tooling\04-apis-and-keys'
& $python -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
```

Each lab documents its own dependencies, test commands and expected results. Keep virtual environments, credentials, generated Git repositories and model checkpoints out of version control.

## Curriculum sources

The lab sequence follows [AI Engineering from Scratch](https://aiengineeringfromscratch.com/) and its [reference repository](https://github.com/rohitg00/ai-engineering-from-scratch). The [roadmap](ROADMAP.md) links each topic to the reference revision used for the course order.
