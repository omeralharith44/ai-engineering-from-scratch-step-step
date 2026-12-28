# 22 · Stochastic Processes

[Previous · Graph Theory for ML](../21-graph-theory/README.md) · [Phase review](../SUMMARY.md) · [Roadmap](../../ROADMAP.md#phase-01)

## 1. The problem

A Java backend samples response time every second. It marks a reading slow above a fixed threshold and triggers an alert when four consecutive readings are slow. Two services each spend a quarter of their time above the threshold. One generates long incidents, the other scattered delays. A histogram discards the order that determines the alert load.

We will predict the chance that **a particular window** of four readings qualifies. Counting the first alert of an incident, or the chance of any alert in an hour, requires a different event definition.

## 2. The concept

A random variable $X_t$ describes one uncertain measurement at time $t$. A stochastic process is a family of such variables with a joint law. A realization is one observed path. A marginal law tells us about one time. A transition law tells us what can happen next, conditioned on the present.

| Model | State | Time | Example |
| --- | --- | --- | --- |
| Finite chain | Fast or slow | Discrete | Service checks |
| Simple random walk | Integer position | Discrete | Accumulated signed changes |
| Brownian motion | Real position | Continuous | Idealized fluctuations |
| Forward diffusion | A vector of real values | Discrete here | A progressively corrupted signal |

A first-order Markov model assumes that once we know the current state, earlier history adds no predictive information about the next step. This is a modeling choice. If the age of an outage matters, store age in the state or use a richer model. Time homogeneity is another choice. A changing noise schedule can still be Markov.

$$
\Pr(X_{t+1}=j\mid X_0,\ldots,X_t)=\Pr(X_{t+1}=j\mid X_t).
$$

For example, a reading one second after Slow is more likely to be Slow than a reading one second after Fast. Both probabilities can depend on the present even when the Markov condition holds.

## 3. Under the hood

From the previous lesson, take a directed graph and put probabilities on the edges leaving each node. A row is the current state, a column is the next state. Use the order `[fast, slow]` throughout.

```mermaid
stateDiagram-v2
    Fast --> Fast: 0.90
    Fast --> Slow: 0.10
    Slow --> Fast: 0.30
    Slow --> Slow: 0.70
```

There are two ways to use the same row.

1. **Follow one path.** From Slow, split the unit interval at 0.30. A uniform draw of 0.12 means Fast. A draw of 0.68 means Slow. Record the state even when it stays the same.
2. **Move all probability mass.** Multiply each current probability by its outgoing edge weights. Add all contributions arriving at each destination. Write to a fresh vector so an early update cannot overwrite a source.

For words, count adjacent pairs within each sentence. In the demo, two sentences start with `cache` and one starts with `worker`. The start row assigns 2/3 and 1/3. Both `cache reads` and `worker reads` lead to the same `reads` row, so the model loses earlier context. An absorbing `<end>` state keeps generation within sentence boundaries. In general, cap the output length because word transitions can cycle.

## 4. Mathematics

### A. Two paths to the same destination

Let $p_t=[1-q_t,q_t]$ be the row distribution at step $t$, where $q_t$ is the chance of Slow. Let $P_{ij}$ be the probability of state $j$ next given state $i$ now. Every row sums to one. The law of total probability gives

$$
p_{t+1,j}=\sum_i p_{t,i}P_{ij},\qquad
p_{t+1}=p_tP,\qquad p_t=p_0P^t.
$$

For the persistent service the two rows are $[0.9,0.1]$ and $[0.3,0.7]$. The second column gives

$$
q_{t+1}=(1-q_t)0.1+q_t0.7=0.1+0.6q_t.
$$

Start slow with $q_0=1$. After one transition $q_1=0.7$. At the next transition, the path Slow → Fast → Slow contributes $0.3\times0.1=0.03$. Slow → Slow → Slow contributes $0.7\times0.7=0.49$. These are disjoint events. Their sum is $q_2=0.52$. The other column gives $0.3\times0.9+0.7\times0.3=0.48$, confirming mass conservation.

### B. Equilibrium, eigenvectors and mixing

A stationary law $\pi$ satisfies $\pi P=\pi$. Solve $q=0.1+0.6q$ by moving $0.6q$ left. Then $0.4q=0.1$ and $q=0.25$, giving $\pi=[0.75,0.25]$. Check the flows in opposite directions. Both $0.75\times0.1$ and $0.25\times0.3$ equal 0.075. For the three-state weather example the analogous equations and sum constraint give $[6,2,3]/11$.

The transpose converts the row equation to $P^\top\pi^\top=\pi^\top$. This is a right eigenvector problem with eigenvalue one. Subtract the equilibrium equation from the recurrence and apply it repeatedly.

$$
q_{t+1}-0.25=0.6(q_t-0.25),\qquad
q_t=0.25+(q_0-0.25)0.6^t.
$$

The second eigenvalue 0.6 measures the fraction of the gap left at every step here. Total variation (TV) measures the largest probability difference over events. For discrete laws $a,b$, it is $\frac12\sum_i |a_i-b_i|$. The factor of one half avoids counting moved mass at both ends. For two states TV reduces to $|q_t-0.25|$. The worst starting gap is 0.75. At eight steps $0.75(0.6)^8=0.01259712$. At nine it is 0.007558272. The first step meeting a tolerance of 0.01 from **every** start is nine.

A finite irreducible chain allows each state to reach every other state and has a unique stationary law. Aperiodicity additionally rules out forced cycles and guarantees convergence here. The deterministic flip between two states has a uniform stationary law, but a point start oscillates forever. With two absorbing states the limiting law depends on the start. A small change between successive iterates alone can also occur when a chain moves very slowly. See the [finite chain notes](https://web.stanford.edu/class/cs265/Lectures/Lecture15/l15.pdf).

### C. Four consecutive slow readings

For a stationary window, the first reading is slow with probability 0.25. Three more transitions must each stay slow. The chain rule of probability gives

$$
\Pr(S,S,S,S)=\pi_S P_{SS}^3.
$$

Independent rows $[0.75,0.25]$ yield $0.25^4=0.00390625$. Persistent rows yield $0.25\times0.7^3=0.08575$. Their ratio is 21.952. If the first reading is already known to be slow, only the last three transitions remain uncertain. The simulation starts Fast, discards that initial state and counts 99,997 overlapping windows in 100,000 readings. Adjacent windows share three observations. Treating the window indicators as independent would misstate uncertainty.

### D. Walks and Brownian motion

Write $S_n=\sum_{i=1}^n D_i$, with independent increments $D_i$ equally likely to equal -1 or +1. A single increment has mean zero and square one. Expand $S_n^2$. Each squared term contributes one in expectation. Each cross term contributes zero by independence and zero means. Thus

$$
E[S_n]=0,\qquad E[S_n^2]=n,\qquad
\mathrm{RMS}(S_n)=\sqrt n.
$$

After two steps the four equally likely endpoints are -2, 0, 0, 2. The signed mean is zero, the mean absolute distance is $(2+0+0+2)/4=1$, and RMS is $\sqrt{(4+0+0+4)/4}=\sqrt2$. For large $n$, the normal approximation gives $E|S_n|\approx\sqrt{2n/\pi}$. At 10,000 steps the expected scale is 100 for RMS and about 79.79 for mean absolute distance. The lattice still constrains parity. In two dimensions each update changes one uniformly chosen axis, preserving a unit step.

Standard Brownian motion starts at zero, has continuous paths and independent Gaussian increments of variance equal to elapsed time. On a grid of spacing $h$, draw $Z$ with mean zero and variance one from a standard normal. The increment is $\sqrt h Z$ because multiplying a random variable by $c$ multiplies variance by $c^2$. At $h=0.01$, 100 steps contribute $100\times0.01=1$ variance. Using $hZ$ would give just 0.01. This simulates grid values. A continuous path has infinitely many intermediate points.

There is a direct bridge from a walk to Brownian motion. Take $m$ independent unit steps per unit time and divide each by $\sqrt m$. Their total variance stays $m(1/m)=1$ as the grid becomes finer. The central limit theorem explains the normal endpoint limit. Convergence of the entire rescaled path requires a stronger functional limit theorem.

The symmetric walk is also a martingale. Given the entire past, the expected next position equals the current position because the next increment has conditional mean zero. This is a statement about a conditional average. The Markov condition instead concerns the full conditional distribution. The persistent service is Markov, yet starting at Slow its next expected slow indicator is 0.7 while the current indicator is 1.

### E. Drift, sampling and optimization

A stochastic differential equation often takes the form $dX_t=b(X_t,t)\,dt+\sigma(X_t,t)\,dB_t$. Drift $b$ gives the systematic rate of motion. The coefficient $\sigma$ sets the strength of fluctuations driven by Brownian motion $B_t$. On a small time grid, the Euler-Maruyama approximation adds $bh+\sigma\sqrt{h}Z$, evaluating both coefficients at the start of the step. Halving the step halves the drift and multiplies the noise standard deviation by $1/\sqrt 2$.

A potential $U(x)=(x^2-1)^2$ has two wells at -1 and +1, a barrier of height one at zero and slope $U'(x)=2(x^2-1)2x$. An Euler step for overdamped Langevin dynamics with unit mobility, temperature $T$ and time step $h$ is

$$
x_{\text{next}}=x-hU'(x)+\sqrt{2Th}Z.
$$

At $x=0.5$ the slope is $4(0.5)(0.25-1)=-1.5$. With $h=0.01$, $T=0.5$ and a sample $Z=-0.4$, the drift adds 0.015 and the noise adds -0.04. The new position is 0.475. At zero temperature only descent remains. Under suitable conditions the continuous process at positive temperature has density proportional to $\exp(-U/T)$. Discretization can bias it. For $U=x^2/2$, $T=1$ and $0<h<2$, a stationary variance $v$ solves $v=(1-h)^2v+2h$, so $v=1/(1-h/2)$. At $h=0.2$ this is 1.111 instead of 1.

Metropolis-Hastings (MH) uses a proposal plus an acceptance decision. For a symmetric Gaussian proposal from $x$ to $y$ and a positive target density $f$, the proposal terms cancel. The accepted flow is proportional to $\min(f(x),f(y))$ times the symmetric proposal density in either direction. This balance preserves the target. With $\ell=\log f$ and a uniform draw $u$ in (0,1), accept if

$$
\log u<\min(0,\ell(y)-\ell(x)).
$$

A density ratio of 0.2 accepts a draw of 0.1 and rejects 0.8. Keep the old state after rejection. The unknown normalizing constant cancels. Asymmetric proposals need the reverse-to-forward proposal ratio. Our equal mixture of two unit-variance normals centered at ±3 has mean zero and variance $1+3^2=10$. We keep 36,000 updates per chain after discarding 4,000. Mode occupancy and spread check different properties from acceptance. Cooling the temperature deliberately changes the target for **simulated annealing**, where we track the best energy.

### F. Forward diffusion and the limits of reconstruction

Every step mixes the current signal $x_{t-1}$ and independent standard Gaussian noise $z_t$. The schedule sets the new noise variance $\beta_t$. Define $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{i=1}^t\alpha_i$.

$$
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}z_t
=\sqrt{\bar\alpha_t}x_0+e_t.
$$

Here $e_t$ is the actual accumulated noise. Start at zero and update it with the same scaled innovations as the signal. For two steps with $\beta_1=0.1$ and $\beta_2=0.2$, the signal factor is $\sqrt{0.9\times0.8}=\sqrt{0.72}$. The noise variance is $0.8\times0.1+0.2=0.28$. In general it is $1-\bar\alpha_t$ by the same recurrence.

The demo uses 256 samples of three sine cycles. With 100 equally spaced noise variances from 0.001 to 0.05, the amplitude factor is 0.273374. A schedule coefficient, a measured correlation and a fraction of total observed power describe different quantities. Dividing by the factor also amplifies estimation error.

- **Recorded noise** gives $(x_t-e_t)/\sqrt{\bar\alpha_t}$. This verifies the simulator using hidden information.
- **Known frequency** projects the noisy signal onto the sine and cosine at bin 3, then divides by the factor. The two basis vectors each have squared norm $256/2=128$, hence the multiplier $2/256$ in the projection. Noise in that same subspace survives.
- **Learned reverse process** would have to infer a denoising direction from data and the step. We do not train one here. The [diffusion paper](https://arxiv.org/abs/2006.11239) explains that later step.

## 5. Visualization

![Equal stationary slow rates with different clustering, and convergence from both starts](outputs/service.png)

Each stripe shows a single path. The curves show exact probabilities across possible paths. See [the first 15 transitions](outputs/probabilities.csv), including the initial state.

![Three walk paths and the density of endpoints over 1000 walks](outputs/walks.png)

The left panel follows time. The right panel fixes the time and compares many possible realizations.

![Three temperatures produce different patterns of barrier crossings](outputs/wells.png)

A sign change can be followed immediately by a return. A count of sign changes overstates the number of independent samples.

![Three stages of signal corruption and a frequency-based recovery](outputs/diffusion.png)

The final estimate uses a known frequency. It has no access to the recorded noise.

## 6. Build from scratch

Start with [chain.py](chain.py), then [processes.py](processes.py) and [main.py](main.py). The core uses only the standard library. The central update is small enough to trace.

```python
def advance(self, law: Sequence[float]) -> Vector:
    """Marginalize over every possible source state."""
    current = probabilities(law, self.size)
    return tuple(
        math.fsum(p * row[j] for p, row in zip(current, self.rows, strict=True))
        for j in range(self.size)
    )
```

The validation step rejects malformed rows and only adjusts small rounding drift. The outer loop selects the destination. The inner loop pairs the probability of each source with its entire transition row. `row[j]` selects the needed edge. `math.fsum` adds the incoming contributions. The tuple collects all destinations in a new immutable distribution.

## 7. Code explanation

- `after` starts at a point mass and applies `advance` exactly as many times as requested. `power_limit` checks adjacent laws. `mixing_time` checks all point starts against a supplied stationary target and returns `None` if its budget expires.
- `Random` is passed in like a Java dependency. Seeding restores a stream only when calls consume the same draws in the same order. In Python an assignment evaluates the right hand side before the target index. Choosing the axis on its own line keeps the NumPy replay in sync.
- `endpoints` represents positive increments by set bits. With $k$ positives and $n-k$ negatives the sum is $2k-n$. Python integers grow to store all bits. Java would need multiple machine words for long walks.
- `metropolis` uses `log1p(-u)` to avoid taking a logarithm at zero. The proposal count excludes the initial state. A proposal outside support can have log density of negative infinity. A rejected move occupies time.
- `diffuse` saves the full history for inspection. Replace history with the current vector and a running product for a streaming application.

| Calculation | Time | Extra storage including output |
| --- | --- | --- |
| One dense update, K states | O(K²) | O(K) beyond the matrix |
| Worst-start check through t updates | O(tK³) for positive t | O(K²) |
| Sample t transitions by linear row scan | O(tK) | O(t) |
| R endpoints with n steps | O(Rn) bit work | R outputs plus n temporary bits |
| Scalar Langevin or MH, t constant-cost steps | O(t) | O(t) with history |
| Diffusion with d coordinates over t steps | O(td) | O(td) with history |

## 8. Execution

Run these commands in PowerShell from the learning project root. The optional [packages](requirements.txt) are only needed by [compare.py](compare.py) and [figures.py](figures.py).

```powershell
$lab = '.\01-math-foundations\22-stochastic-processes'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

Observed on CPU with fixed seeds.

```text
Independent | slow=25.00%  four slow=0.3906%  observed=0.4490%
Persistent | slow=25.00%  four slow=8.5750%  observed=8.6903%
Slow start | [1.0, 0.7, 0.52, 0.412, 0.3472, 0.30832]
Worst-start TV <= 0.01 | steps = 9
Weather equilibrium | [0.545455, 0.181818, 0.272727]
Word chain | <start> worker reads logs <end>
Walk n=100 | mean=-0.524  mean absolute=8.108  RMS=10.213  expected RMS=10.000
Walk n=1000 | mean=1.148  mean absolute=25.228  RMS=31.859  expected RMS=31.623
Walk n=10000 | mean=3.960  mean absolute=78.432  RMS=97.516  expected RMS=100.000
2D after 100 steps | (-12, 0)
Brownian at t=1 | mean=-0.0020  variance=1.0273
Double well T=0.05 | sign changes=0  positive fraction=0.000
Double well T=0.5 | sign changes=199  positive fraction=0.752
Double well T=1 | sign changes=318  positive fraction=0.493
MH start=-3 | accepted=53.38%  left=48.49%  mean=0.099  std=3.157
MH start=+3 | accepted=53.55%  left=49.80%  mean=0.015  std=3.170
Annealing | best x=0.999066  energy=8.716e-06
Diffusion t=100 | alpha_bar=0.074734  amplitude factor=0.273374
Noisy | RMSE=1.1737e+00
Known frequency | RMSE=2.0900e-01
Recorded noise | RMSE=1.5050e-15
NumPy | 52 chains  maximum equilibrium gap=1.018e-13
NumPy | 40 walk paths and frequency projection passed
PyTorch CPU | 81 gradients  100 diffusion steps  gap=1.554e-15
```

The empirical window frequencies differ from equilibrium calculations because each simulated stream is finite and starts Fast. After 100 steps of diffusion, the known-frequency reconstruction reduces root mean squared error from 1.1737 to 0.2090. The near-zero recorded-noise error is an algebra check. Both [chain tests](tests/test_chain.py) and [process tests](tests/test_processes.py) passed in both modes, totaling 46 distinct tests. Cases include invalid probabilities, a periodic chain, absorbing states, walk parity, zero proposals, rejected proposals and the noise recurrence.

## 9. Production approach

Use [NumPy eigenvectors](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html) of the transpose to cross-check small problems, then inspect normalization and the fixed-point residual. Large sparse systems favor matrix-vector products. Monitor transition counts, sampling cadence and regime changes. Estimate uncertainty by respecting time dependence. For MCMC, compare dispersed starts, trace plots, effective sample sizes and [convergence diagnostics](https://mc-stan.org/docs/reference-manual/analysis.html). Increasing the number of correlated samples alone does not fix missed modes.

The comparison checks matrix powers and eigenvectors across 52 chains, cumulative sums for 40 walk paths, a Fourier projection, PyTorch gradients at 81 points and an independent cumulative-product expansion over 100 diffusion steps. These CPU checks do not evaluate a learned model or a deployed service.

## 10. Real-world applications

Service monitoring needs ordered events. Generation needs a state with enough context. The last word alone discards information that later language models can use. In mini-batch gradient descent the sampled rows introduce gradient noise. Its scale and direction can change with the parameters and batch construction. A noisy training trace by itself gives no guarantee of sampling a desired distribution. The [process guide](outputs/process-guide.md) connects each use to a diagnostic.

### Course alignment

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/stochastic-processes) and [online notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/22-stochastic-processes/docs/en.md) introduce walks, chains, Brownian motion, Langevin dynamics and MCMC. The local reference includes [pinned notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/docs/en.md), [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/code/stochastic.py), [Julia](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/code/stochastic.jl) and a [selection guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/outputs/prompt-stochastic-process-advisor.md). No upstream test suite was present for this lesson. The Python demo reported correlation 0.2891 at step 100 on its own two-tone signal. The local example uses a single tone and measures the gain directly from the schedule. The reference counts the initial state in its sample budget. This lab requires at least one proposal, avoiding division by zero in the single-state case. Julia was reviewed only because its executable was unavailable.

[Previous · Graph Theory for ML](../21-graph-theory/README.md) · [Phase review](../SUMMARY.md) · [Next · What Is Machine Learning](../../02-ml-fundamentals/01-what-is-machine-learning/README.md)
