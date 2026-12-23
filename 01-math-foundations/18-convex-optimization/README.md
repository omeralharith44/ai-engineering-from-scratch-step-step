# 18 · Convex Optimization

[Roadmap](../../ROADMAP.md#phase-01) · [Run the lab](main.py) · [Decision checklist](outputs/convexity-checklist.md) · [External comparisons](compare.py)

## 1. The problem

The [linear systems lab](../17-linear-systems/README.md) fitted setup time $s$ and incremental cost $c$ from four synthetic observations. Batch sizes 1, 2, 3 and 4 took 8, 12, 14 and 17 ms. A solver returned $(5.5,2.9)$ with squared error 0.70 ms². Could another pair do better? Does a tiny gradient settle that question? What changes when an operational constraint excludes the unconstrained optimum?

We will answer the first question algebraically, exhibit a counterexample to a stopping rule and solve a separate resource allocation problem with a certificate.

## 2. The concept

A **feasible set** contains the decisions allowed by all constraints. A set $C$ is convex when the entire straight segment from $a$ to $b$ stays in $C$ for every pair of points in it. With a fraction $0\le t\le1$, that segment consists of $z=(1-t)a+tb$. A filled disk, a halfspace and their intersection are convex. The circumference alone excludes the midpoint of two opposite points.

A function $f$ on a convex domain is convex when the height at $z$ never exceeds the height obtained by interpolating the endpoint values.

```math
f((1-t)a+tb)\le(1-t)f(a)+tf(b).
```

For $f(x)=x^2$, $a=-1$, $b=2$ and $t=1/2$, the position is 0.5. The curve height is 0.25. The chord height is $(1+4)/2=2.5$. The difference between the two heights is 2.25. The general identity proves the result for all choices.

```math
(1-t)a^2+tb^2-((1-t)a+tb)^2=t(1-t)(a-b)^2\ge0.
```

For minimization, convexity of both the objective and feasible set matters. Suppose a local minimizer $a$ has a feasible competitor $b$ with $f(b)<f(a)$. For any small positive $t$, convexity puts $z$ inside the feasible set and gives $f(z)\le f(a)+t(f(b)-f(a))<f(a)$. Such points can lie arbitrarily close to $a$. This contradicts local minimality. Every local minimum is therefore global.

- Convex functions can have many minimizers. The function $x^2$ in the plane ignores $y$.
- Strict convexity makes the inequality strict for distinct endpoints and interior fractions. It gives at most one minimizer. The function $e^x$ on the whole real line never attains its infimum of zero.
- Strong convexity requires a common positive lower bound on curvature in the smooth case. The function $x^4$ is strictly convex but its second derivative vanishes at zero.
- Nonnegative sums and pointwise maxima of convex functions preserve convexity, as does composition with an affine map. This covers absolute value and ReLU, including the corner at zero. Failure of one sufficient rule calls for further analysis.

## 3. Under the hood

[The chord search](curvature.py) draws two points in a bounded square and a location on their segment. It stores the largest positive difference above tolerance and the inputs that produced it. A reliable violation refutes convexity. Passing finite tests cannot establish a universal inequality. For $h(x)=\max(0,1-10^6|x|)$ the seeded search missed the narrow peak. At the endpoints $-1$ and $1$ the function is zero, while $h(0)=1$.

For a differentiable convex function the tangent plane gives a global lower bound. Apply the chord inequality to the segment from $u$ to $v$, subtract $f(u)$, divide by $t>0$ and let $t$ approach zero.

```math
f(v)\ge f(u)+\nabla f(u)^T(v-u).
```

A zero gradient therefore certifies an unconstrained optimum for a differentiable convex function. At a boundary a nonzero gradient may point toward infeasible improvements. With a nonsmooth loss, a supporting slope can play the role of a derivative.

```mermaid
flowchart TD
    A[Identify the variable and domain] --> B[Check the feasible set and objective]
    B --> C[Prove curvature or find a counterexample]
    C --> D[Choose a solver and stopping rule]
    D --> E[Inspect the returned point]
    E --> F[Unconstrained gradient or constrained KKT residuals]
    E --> G[Compare starts for a nonconvex objective]
```

## 4. Mathematics

### Hessian and the timing fit

The gradient collects first partial derivatives. The Hessian $H_{ij}=\partial^2 f/\partial w_i\partial w_j$ measures how one gradient component changes as a parameter moves. Along $w+td$ the second derivative is $d^TH(w+td)d$. A twice continuously differentiable objective on an open convex domain is convex exactly when its Hessian is positive semidefinite everywhere. Every eigenvalue must then be nonnegative.

Write $w=(s,c)^T$, $A$ for the columns of ones and item counts, and $b$ for the observations. Use the sum of squared errors without a factor of one half.

```math
\begin{aligned}
J(w)&=\|Aw-b\|_2^2,\\
\nabla J(w)&=2A^T(Aw-b)=
\begin{bmatrix}8s+20c-102\\20s+60c-284\end{bmatrix},\\
H&=2A^TA=\begin{bmatrix}8&20\\20&60\end{bmatrix}.
\end{aligned}
```

For any direction $d$, $d^THd=2\|Ad\|_2^2$. The two columns of the design are independent, so this is positive for every nonzero $d$. This proves strict convexity. In fact the constant Hessian has a positive minimum eigenvalue, giving strong convexity.

For a symmetric matrix with entries $a,b,b,c$, the characteristic polynomial is $\lambda^2-(a+c)\lambda+ac-b^2$. The two roots are $(a+c)/2\pm\sqrt{((a-c)/2)^2+b^2}$. Here they are $34\pm\sqrt{1076}$, approximately 1.19756 and 66.8024. At $(5.5,2.9)$ the gradient entries are $44+58-102=0$ and $110+174-284=0$. For any displacement $d$ the new loss equals $0.70+\|Ad\|_2^2$. This proves that the fit is uniquely optimal for these observations.

### Stationary points and curvature

At an interior stationary point a positive definite Hessian implies a strict local minimum, a negative definite Hessian implies a strict local maximum, and mixed signs give a saddle. A zero eigenvalue leaves some directions undecided. For $f(x,y)=xy$ the Hessian has eigenvalues $-1,1$. At the origin the paths $y=x$ and $y=-x$ give $x^2$ and $-x^2$.

The curved valley $R(x,y)=(1-x)^2+100(y-x^2)^2$ from [optimization](../08-optimization/README.md) has

```math
\nabla R=\begin{bmatrix}2(x-1)-400x(y-x^2)\\200(y-x^2)\end{bmatrix},\qquad
H_R=\begin{bmatrix}2+1200x^2-400y&-400x\\-400x&200\end{bmatrix}.
```

Both $(1,1)$ and $(-1,1)$ give the same pair of positive eigenvalues because only the off-diagonal signs change. Their gradients differ. The former has value zero, the smallest possible sum of squares. The latter has a descent direction. At $(0,1)$ the eigenvalues are $-398$ and $200$, a counterexample to global convexity. Its gradient is nonzero, so this point is not a stationary saddle.

### Gradient descent and Newton steps

Let $g$ be the current gradient, $d$ a trial displacement and $\eta$ a fixed positive step size. Gradient descent uses $d=-\eta g$. A local quadratic model is $f(w)+g^Td+\tfrac12 d^THd$. Differentiating with respect to $d$ gives $g+Hd$. With a positive definite Hessian the minimizing displacement solves $Hd=-g$. We eliminate a variable using the [previous lesson](../17-linear-systems/README.md). At zero in the timing problem the right-hand side is $(102,284)$, so the Newton step recovers $(5.5,2.9)$.

For $f(x,y)=cx^2+y^2$ with $c\ge1$, the gradient is $(2cx,2y)$ and the Hessian diagonal is $(2c,2)$. Its condition number is $c$. Starting at $(10,10)$ and setting $\eta=1/(2c)$ makes the first coordinate zero in one step. The second becomes $10(1-1/c)^k$ after $k$ steps. For $c=50$, the first update gives $(0,9.8)$ with loss 96.04. For $k\ge1$, the loss is $100(0.98)^{2k}$. Solving $100(0.98)^{2k}<10^{-10}$ gives $k>\log(10^{-12})/(2\log(0.98))$, so the first integer is 684. The Newton displacement is $(-10,-10)$ for this quadratic. Convexity alone cannot protect a large fixed step. At $\eta=0.02$ the first coordinate flips sign forever for $c=50$.

A general smooth objective needs more care. The Newton path uses an Armijo test $f(w+\alpha d)\le f(w)+10^{-4}\alpha g^Td$, starting with $\alpha=1$ and halving if needed. If the Hessian fails the positive pivot checks the algorithm tries steepest descent. Near a regular minimum with locally Lipschitz Hessian, full Newton steps can have quadratic error decay. For $e^x-1-x+y^2$ on $y=0$, the update is $x_{\mathrm{new}}=x-1+e^{-x}$. The leading term near zero is $x^2/2$. Compare consecutive errors in the output.

### Lagrange multipliers, KKT and duality

Two continuous allocations $x,y$ have preferred values $(3,3)$. One unit of $y$ costs twice as much as one unit of $x$. Minimize $f=(x-3)^2+(y-3)^2$ with an exact spend $x+2y=B$, or a cap $x+2y\le B$. We impose only this single affine constraint. The illustrated budgets give positive allocations automatically.

Write $g=x+2y-B$ and $\mathcal L=f+\lambda g$. At the equality solution, stationarity in the two coordinates gives $2(x-3)+\lambda=0$ and $2(y-3)+2\lambda=0$. Substitute $x=3-\lambda/2$ and $y=3-\lambda$ into the equation. Then $9-5\lambda/2=B$, hence $\lambda=2(9-B)/5$. At $B=4$, $\lambda=2$ and the allocation is $(2,1)$. Its cost is $1+4=5$. The gradient $(-2,-4)$ is perpendicular to the feasible direction $(2,-1)$.

An equality multiplier is unrestricted in sign. For the upper bound, use $\lambda=\max(0,2(9-B)/5)$. Check the four Karush-Kuhn-Tucker conditions.

| Condition | Test at budget 4 |
| --- | --- |
| Primal feasibility | $g=2+2-4=0\le0$ |
| Dual feasibility | $\lambda=2\ge0$ |
| Stationarity | $(-2,-4)+2(1,2)=(0,0)$ |
| Complementary slackness | $\lambda g=2(0)=0$ |

At budget 9 the cap is active but its multiplier is zero. At budget 10 the cap has unused capacity. Forcing an exact spend there moves the solution to $(3.2,3.4)$ and the multiplier to $-0.4$. For the cap below 9 the best loss is $(9-B)^2/5$ with derivative $-\lambda$. A small increase in budget near 4 reduces the optimal loss by about twice that increase.

The dual function is the infimum of the Lagrangian over the decision variables for a fixed multiplier. Substituting the minimizing $x,y$ gives

```math
d(\lambda)=(9-B)\lambda-\frac54\lambda^2.
```

For a feasible cap allocation and a nonnegative multiplier, $d(\lambda)\le\mathcal L\le f$. Maximizing the lower bound at $B=4$ gives $d(2)=10-5=5$. A feasible value of 5 reaches this bound, certifying optimality. A gap alone can mislead. At the infeasible point $(3,3)$ with $\lambda=0$, both numbers are zero. For convex programs KKT conditions suffice for optimality. A suitable constraint qualification such as Slater's condition supplies the usual necessity and strong-duality guarantees. The cap has a strictly feasible point in the illustrated range.

### Regularization as a constraint

Project the preferred weights $(3,2)$ onto two different unit balls. Projection minimizes squared Euclidean distance to the target. For the L2 disk, normalization gives $(3,2)/\sqrt{13}$. On the nearest L1 edge $x+y=1$ in the first quadrant, substitute $y=1-x$ and differentiate $(x-3)^2+(-1-x)^2$. The derivative $4x-4$ vanishes at the corner $(1,0)$. Other targets can touch an edge with both weights nonzero.

Projected gradient descent takes a step and returns to the feasible set by projection. At step size 0.25 for this loss, the trial point is halfway to the target. The L1 iteration approaches the corner up to tolerance. An active norm constraint can correspond to a penalty through its multiplier. The radius and penalty coefficient have different meanings. Ridge uses a squared L2 penalty, while LASSO uses L1 and can create exact zeros.

## 5. Visualization

The left figure measures a chord gap. The right slice uses $f(x,0)=(x^2-1)^2+0.2x$. Its values at $-1$ and $1$ average to zero. At their midpoint the function reaches one. Starting gradient descent on opposite sides reaches different local minima.

![Quadratic chord test and the two minima of a tilted double well.](outputs/chords.png)

Each curve below uses the same loss threshold. The [iteration table](outputs/iterations.csv) includes Newton steps. These counts measure updates, not elapsed time.

![Gradient descent histories at three curvature ratios.](outputs/descent.png)

The shaded set contains the feasible weights. Each blue contour has a constant squared distance from the target. The smallest contour that touches the allowed region identifies the constrained fit.

![Projection of one target onto L1 and L2 unit balls.](outputs/projections.png)

## 6. Build from scratch

The core has no external dependencies. The examples here assume the lab directory is on the import path.

```python
from curvature import TIMING, WELLS, chord_gap
from solvers import minimize

assert chord_gap(WELLS.value, (-1, 0), (1, 0), 0.5) == 1
trace = minimize(TIMING, (0, 0))
assert trace.steps == 1
assert abs(trace.losses[-1] - 0.70) < 1e-12
```

```python
from constraints import Allocation, project

case = Allocation(budget=4)
solution = case.solve()
assert solution.verified() and solution.point == (2, 1)
assert not case.check((3, 3), 0).verified()
assert project((3, 2), radius=1, norm=1) == (1, 0)
```

## 7. Code explanation

- [curvature.py](curvature.py) represents a symmetric two-dimensional Hessian using entries $(H_{11},H_{12},H_{22})$. The spectrum routine uses the determinant divided by the larger-magnitude eigenvalue for the other root. Scaling and cancellation can still matter near singularity.
- [solvers.py](solvers.py) stores a trace of points and objective values. The starting point counts as zero updates. A loss target uses strict inequality. A small gradient, a rejected line search and a spent budget are distinct stopping reasons. Positive pivots guard the Newton solve. The method may still stop at a saddle.
- [constraints.py](constraints.py) separates candidate construction from certificate checking. A second solver descends in the allocation variables and ascends in the multiplier. Only inequality multipliers are projected onto the nonnegative line. A fixed simultaneous update can fail on other problems or step sizes. Check the returned certificate.
- [main.py](main.py) uses frozen data classes with functions supplied as values. A Java record can bundle two coordinates. A Java functional interface can evaluate the loss. Python type hints provide tooling rather than runtime shape enforcement. The code checks finite inputs on the numerical paths.
- The two-dimensional teaching operations have fixed cost per update. For $n$ variables, GD uses one gradient plus $O(n)$ update work. Dense Newton also builds a Hessian with $O(n^2)$ storage and typically spends $O(n^3)$ on a direct solve. Each backtracking trial costs a function evaluation. Saving $k$ iterates takes $O(kn)$ storage. The chord search stores only its strongest witness and runs in linear time in the trial count at fixed dimension.

## 8. Execution

Run in Windows PowerShell from the learning project root. The core and [tests](tests/) work with site packages disabled. [Optional dependencies](requirements.txt) enable external checks and graphs.

```powershell
$lab = '.\01-math-foundations\18-convex-optimization'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

### Core output

```text
Batch | Newton steps=1  costs=(5.5, 2.9)  SSE=0.700  eigenvalues=(1.19756, 66.8024)
Chord search | quartic   violations=0/2000
Chord search | sine      violations=1000/2000
Chord search | squares   violations=0/2000
Chord search | product   violations=995/2000
Chord search | ReLU      violations=0/2000
Narrow peak | violations=0/2000  midpoint gap=1
Rosenbrock | p=(1, 1)  gradient=(0, 0)  eigenvalues=(0.399361, 1001.6)
Rosenbrock | p=(-1, 1)  gradient=(-4, 0)  eigenvalues=(0.399361, 1001.6)
Rosenbrock | p=(0, 1)  gradient=(-2, 200)  eigenvalues=(-398, 200)
Loss below 1e-10 | start=(10, 10)  GD rate=1/(2c)
c=  1  GD=    1  Newton=1  GD loss=0.000e+00
c= 10  GD=  132  Newton=1  GD loss=8.318e-11
c= 50  GD=  684  Newton=1  GD loss=9.937e-11
c=100  GD= 1375  Newton=1  GD loss=9.926e-11
c=500  GD= 6901  Newton=1  GD loss=9.994e-11
Newton errors | 0.1 -> 0.004837 -> 1.168e-05 -> 6.823e-11
Damped Newton | steps=21  halvings=7  stop=target  loss=3.744e-21
Two wells | start=-2  end=-1.02412  value=-0.20244  stop=stationary
Two wells | start=2  end=0.97399  value=0.19743  stop=stationary
Budget =   4  best=(2, 1)  multiplier=2  cost=5  gap=0.0e+00  iterative steps=277
Budget <=  4  best=(2, 1)  multiplier=2  cost=5  gap=0.0e+00  iterative steps=276
Budget <=  9  best=(3, 3)  multiplier=0  cost=0  gap=0.0e+00  iterative steps=103
Budget <= 10  best=(3, 3)  multiplier=0  cost=0  gap=0.0e+00  iterative steps=103
Budget =  10  best=(3.2, 3.4)  multiplier=-0.4  cost=0.2  gap=0.0e+00  iterative steps=280
L1 ball | best=(1, 4.54747e-13)  projected steps=40
L2 ball | best=(0.83205, 0.5547)  projected steps=2
```

The sinusoid probe concerns the sampled domain. ReLU passes because it is the maximum of two affine functions. The quadratic comparison starts every run at the same point. The nonquadratic Rosenbrock experiment uses a different start and threshold. A final L1 coordinate around $4.55\times10^{-13}$ is the iterative approximation of the exact zero.

### Independent checks

```text
PyTorch CPU + NumPy | 100 gradients, Hessians and spectra  max Hessian gap=9.09e-13
Timing | lstsq, Newton and L-BFGS-B  SSE=0.700000
SciPy SLSQP | 42 budget cases  largest distance=5.86e-07
Norm balls | 8 closed-form, projected and SLSQP solutions agree
```

[compare.py](compare.py) compares analytical derivatives against CPU automatic differentiation and eigenvalues against a symmetric eigensolver. It uses a separate least-squares fit, a limited-memory optimizer and 42 constrained fits. In the norm comparison, four linear inequalities represent the L1 ball. Providing analytical constraint Jacobians resolved a numerical line-search failure. The checks require solver success and independently compare the projected coordinates and norms.

All 51 distinct [curvature and solver](tests/test_curvature.py) and [constraint](tests/test_constraints.py) tests passed in both modes. The suite covers finite-difference derivatives, equality and cap signs, missed peaks, the gradient stability boundary, invalid inputs, budget exits, zero-radius balls, projection idempotence and a stationary saddle.

## 9. Production approach

Use the [convexity checklist](outputs/convexity-checklist.md) to identify which guarantees apply. In a linear fit with poorly conditioned features prefer a direct QR or SVD least-squares routine. A full Hessian for a million parameters would contain a trillion entries, about 8 TB at eight bytes each before factorization. L-BFGS keeps a limited history of displacement and gradient differences. Newton-CG can work with Hessian-vector products. Natural gradient uses a Fisher metric, which K-FAC approximates in structured blocks. Adam tracks moments of gradients. Its second moment is not generally the Hessian diagonal.

Check status, scaling and derivatives independently when using [SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html). The solver's inequality convention uses a nonnegative constraint function, so the comparison supplies budget minus spending. [PyTorch Hessians](https://docs.pytorch.org/docs/stable/generated/torch.autograd.functional.hessian.html) validate derivatives at sampled points. The [Stanford text on convex optimization](https://web.stanford.edu/~boyd/cvxbook/) gives the broader assumptions behind duality, optimality and damped Newton methods.

## 10. Real world applications

- For a Java inference service, fit setup and per-item costs from timings. Separately optimize continuous capacity shares under a budget. Integer worker counts require a discrete model or an explicit rounding and feasibility check.
- Squared loss and logistic loss with a fixed linear design are convex in the coefficients. Hinge loss is a maximum of affine terms. A softmax cross-entropy can be convex in logits even when the network training objective is nonconvex in layer weights.
- In a support vector machine, dual variables weight training examples and dot products can be replaced by a suitable kernel. Later lessons develop the model itself.
- Jointly training two scalar factors already gives a nonconvex example. For $(uv-1)^2$ both $(1,1)$ and $(-1,-1)$ attain zero while the midpoint gives one. Deep networks can offer many useful parameter settings. Stochastic gradient noise can help move away from some saddles. Neither observation guarantees global optimization or good performance on new data. See [optimization for training deep models](https://www.deeplearningbook.org/contents/optimization.html).

### Course alignment

The [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations) and [indexed lesson](https://aiengineeringfromscratch.com/learn/math-foundations/convex-optimization) place this lab after Linear Systems. The pinned [English lesson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization/docs/en.md), [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization/code/convex.py), [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization/code/convex.ts), [Julia](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization/code/convex.jl) and [reference checklist](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization/outputs/skill-convexity-checker.md) define the scope. The lab keeps numerical probes separate from proofs, solves a linear system for the Newton direction, checks a common loss threshold and compares exact and iterative constrained solutions. It distinguishes convexity, uniqueness and strong duality.

[Previous · Linear Systems](../17-linear-systems/README.md) · [Next · Complex Numbers for AI](../19-complex-numbers/README.md)
