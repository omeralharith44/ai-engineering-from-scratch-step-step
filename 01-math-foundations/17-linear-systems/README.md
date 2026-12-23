# 17 · Linear Systems

[Curriculum](../../ROADMAP.md#phase-01) · [Batch timing demo](main.py) · [Solver guide](outputs/solver-guide.md) · [Comparisons](compare.py)

## 1. The problem

An inference endpoint spends time preparing a request and processing its items. A one-item batch takes 8 ms. Charging 8 ms for every item would predict 24 ms for a batch of three. A measured three-item batch takes 14 ms.

Assume, over this small workload range, one setup cost $s$ in milliseconds per batch and an incremental cost $c$ in milliseconds per item. With $k$ items the total is $s+kc$. These synthetic measurements isolate the problem. Queues, parallel work, cache state and hardware saturation can all break this assumption in a real service.

The [previous lab](../16-sampling-methods/README.md) investigated which requests to measure. Here the issue is whether the chosen measurements contain enough independent information to separate two costs.

## 2. The concept

Write one row per measurement. The first coefficient is one because setup happens once. The second coefficient is the number of items.

```math
\underbrace{\begin{bmatrix}1&1\\1&3\end{bmatrix}}_{A}
\underbrace{\begin{bmatrix}s\\c\end{bmatrix}}_{x}
=\underbrace{\begin{bmatrix}8\\14\end{bmatrix}}_{b}.
```

For $m$ equations and $n$ unknowns, $A$ is an $m$ by $n$ matrix, $x$ has $n$ entries and $b$ has $m$. A forward calculation predicts $Ax$ from known costs. A solve recovers the costs from the observed totals.

- **Rows.** Each equation defines a line in the plane of possible costs. The point $(5,3)$ lies on both lines.
- **Columns.** A weighted combination of the setup column and the item column must produce the observed totals. In this case $5(1,1)^T+3(1,3)^T=(8,14)^T$. Each coordinate now refers to a run.
- **Column space.** All attainable prediction vectors form a subspace of the observation space. An exact solution exists when $b$ belongs to that subspace.

Rank counts independent directions. Appending $b$ to $A$ gives the augmented matrix $[A\mid b]$. If its rank increases, the observations add a direction the features cannot produce. Otherwise there are $n-\operatorname{rank}(A)$ free parameters.

| Measurements | Rank of A | Augmented rank | Exact solutions |
| --- | ---: | ---: | --- |
| 1 item in 8 ms and 3 in 14 ms | 2 | 2 | One |
| Two copies of 1 item in 8 ms | 1 | 1 | Infinitely many, with $s+c=8$ |
| 1 item in both 8 ms and 9 ms | 1 | 2 | None |
| 1, 2, 3 items in 8, 11, 14 ms | 2 | 2 | One, even with an extra row |

A wide system can also be inconsistent. The rows $(0,1,1)$ and $(0,2,2)$ with targets 2 and 3 would require twice 2 to equal 3. Shape alone cannot settle consistency.

## 3. Under the hood

Subtract the first equation from the second. Both coefficients of $s$ are one, so the difference measures the cost of two extra items.

```math
\left[\begin{array}{cc|c}1&1&8\\1&3&14\end{array}\right]
\xrightarrow{R_2\leftarrow R_2-R_1}
\left[\begin{array}{cc|c}1&1&8\\0&2&6\end{array}\right].
```

The last row gives $2c=6$ and $c=3$. Substitute upward to get $s=8-3=5$. Verify both original measurements. A five-item batch would take $5+5(3)=20$ ms under the model.

Gaussian elimination repeats the same operation column by column. In column $j$, the pivot is the entry used for division. For each row $i$ below it compute $m_{ij}=a_{ij}/a_{jj}$, then subtract $m_{ij}$ times the pivot row from the entire remaining row, including its target. The operation is reversible. An all-zero row with a nonzero target exposes a contradiction.

**Partial pivoting** moves the remaining row with the largest absolute entry in the active column into place. If the first two rows are $(0,1)$ and $(1,1)$ with totals 3 and 8, swapping both rows and targets avoids division by zero. For entries $0.001$ and $1$, a swap changes the elimination multiplier from 1,000 to 0.001. This limits local amplification. It cannot create missing information.

```mermaid
flowchart LR
    A[Rows and targets] --> B[Check shape and values]
    B --> C[Select pivot and swap]
    C --> D[Subtract multiples]
    D --> E[Upper triangle]
    E --> F[Back substitute]
    F --> G[Measure original residual]
    B --> H[Exact ranks for small integer data]
    H --> I[Unique, infinite or inconsistent]
```

## 4. Mathematics

### Reuse elimination with LU

Let $P$ record the row order, $L$ hold elimination multipliers below a unit diagonal and $U$ be the upper triangle. Then $PA=LU$. The batch example needs no swap.

```math
\begin{bmatrix}1&1\\1&3\end{bmatrix}=
\begin{bmatrix}1&0\\1&1\end{bmatrix}
\begin{bmatrix}1&1\\0&2\end{bmatrix}.
```

First solve $Ly=Pb$ from the top. Here $y_1=8$ and $y_2=14-8=6$. Then solve $Ux=y$ from the bottom. For the next pair of measurements $(7,15)$ the same factors give $y=(7,8)$ and $x=(3,4)$. Later row swaps must move the previously stored columns of $L$ as well.

### Inconsistent measurements and least squares

Add observations of 12 ms at size 2 and 17 ms at size 4. The original two costs predict 11 and 17 ms. One mismatch rules out an exact solution. Use the residual $r=b-Ax$, measured minus predicted. Minimize the sum of squared errors $J(x)=r^Tr$. Squaring stops positive and negative errors from canceling.

```math
\begin{aligned}
J(x)&=b^Tb-2x^TA^Tb+x^TA^TAx,\\
\nabla J(x)&=-2A^Tb+2A^TAx,\\
\nabla J(x)=0 &\Longrightarrow A^TAx=A^Tb.
\end{aligned}
```

The cross terms are equal scalars. Differentiating the symmetric quadratic contributes $2A^TAx$. The gradient vanishes when $A^Tr=0$, so the residual is perpendicular to every feature column. Moving to $x+d$ for any displacement $d$ adds $\|Ad\|_2^2$ to this minimum because the cross term vanishes. Independent columns make the minimizer unique.

For item counts $(1,2,3,4)$ and times $(8,12,14,17)$ the columns are ones and counts. Their dot products are $4$, $1+2+3+4=10$ and $1+4+9+16=30$. Against the targets the totals are $51$ and $8+24+42+68=142$.

```math
\begin{aligned}
4s+10c &=51, &10s+30c&=142,\\
(30-25)c&=142-2.5(51)=14.5, & c&=2.9,\\
s&=(51-29)/4=5.5.
\end{aligned}
```

Predictions are $(8.4,11.3,14.2,17.1)$. The squared error is $0.16+0.49+0.04+0.01=0.70$ ms². Residuals sum to zero and their dot product with the counts is $-0.4+1.4-0.6-0.4=0$. This is ordinary linear regression with an explicit intercept.

**Reference arithmetic check.** The same design with targets $(3,5,6,8)$ gives $A^Tb=(22,63)^T$. Subtracting 2.5 times the first equation from the second yields $5c=63-55=8$. Therefore $c=1.6$ and $s=(22-16)/4=1.5$. The slope 1.7 in the pinned notes would give $4(1.5)+10(1.7)=23$ instead of 22. Both our solvers and NumPy check the corrected pair.

### QR, Cholesky and the pseudoinverse

**Thin QR** factors independent columns into $A=QR$ with $Q^TQ=I$ and upper triangular $R$. Modified Gram-Schmidt subtracts projections on directions already constructed before normalizing each remainder. The implementation repeats that pass to reduce residual overlap.

For the four observations the normalized constant column is $q_1=(1,1,1,1)^T/2$. Its dot product with the count column is 5. Subtract $5q_1$ to leave $v=(-1.5,-0.5,0.5,1.5)^T$ of length $\sqrt5$. Set $q_2=v/\sqrt5$. Thus

```math
R=\begin{bmatrix}2&5\\0&\sqrt5\end{bmatrix},\qquad
Q^Tb=\begin{bmatrix}25.5\\14.5/\sqrt5\end{bmatrix}.
```

Solving $Rx=Q^Tb$ gives $c=14.5/5$ and $s=(25.5-5c)/2$. This avoids forming the Gram matrix. The projection $QQ^Tb$ is the closest attainable prediction to $b$.

**Cholesky** applies to symmetric positive definite (SPD) matrices. Symmetry means $A=A^T$. Positive definiteness means $v^TAv>0$ for every nonzero $v$. For $A=LL^T$, each new diagonal is the square root of the diagonal left after subtracting earlier squared entries.

```math
\begin{bmatrix}4&2\\2&5\end{bmatrix}=
\begin{bmatrix}2&0\\1&2\end{bmatrix}
\begin{bmatrix}2&1\\0&2\end{bmatrix}.
```

The entries follow from $\sqrt4=2$, $2/2=1$, then $\sqrt{5-1^2}=2$. Solve $Ly=b$ and $L^Tx=y$. The log determinant is twice the sum of the logs of the diagonal of $L$. A covariance or Gram matrix can be singular. In particular $v^TA^TAv=\|Av\|^2$ is positive for all nonzero $v$ exactly when the columns are independent.

**Pseudoinverse.** With the [SVD](../11-singular-value-decomposition/README.md) $A=U\Sigma V^T$, the minimum-norm least-squares vector is $A^+b=V\Sigma^+U^Tb$. Reciprocate singular values above the numerical cutoff and discard unresolved directions. For a single nonzero row $a^T$, the shortest exact vector is $ab/(a^Ta)$. Any added perpendicular component increases its squared length. The single observation $s+c=8$ yields $(4,4)$. This choice expresses a length preference. A second distinct workload supplies evidence for separating the costs.

### Conditioning and ridge

The 2-norm condition number for a nonsingular square matrix is $\kappa_2(A)=\sigma_{\max}/\sigma_{\min}$. With fixed $A$ and nonzero $b$, relative solution change is bounded by $\kappa_2(A)$ times relative target change. This is a worst-case bound. Actual sensitivity depends on direction.

Let a normalized workload change from 1 to 1.01 units. The difference of the two equations gives $0.01c=t_2-8$. Moving $t_2$ from 8.03 to 8.04 moves $c$ from 3 to 4 and $s$ from 5 to 4. Changing the workload from 1 to 3 instead reduces the same timing perturbation to a cost shift of $0.01/2=0.005$ ms.

For a two-by-two matrix with entries $p,q,r,s$ in row order, the squared hypotenuses $(p+s)^2+(q-r)^2$ and $(p-s)^2+(q+r)^2$ equal the sum of squared singular values plus or minus twice the determinant. Taking square roots gives the sum and absolute difference of the singular values, in either order. Their average is $\sigma_{\max}$. The product of singular values is $|\det A|$. The small diagnostic in `fitting.py` rescales first and uses $\sigma_{\max}^2/|\det A|$. Subtraction in the determinant can still lose precision. Prefer SVD for general inputs.

With full column rank $\kappa_2(A^TA)=\kappa_2(A)^2$ in exact arithmetic. A very small singular direction can vanish in floating-point formation of the Gram matrix. Ridge changes the objective to $\|b-Ax\|_2^2+\lambda\|x\|_2^2$. Differentiation adds $2\lambda x$ and produces

```math
(A^TA+\lambda I)x=A^Tb,\qquad
\kappa_2(A^TA+\lambda I)
=\frac{\sigma_{\max}^2+\lambda}{\sigma_{\min}^2+\lambda}.
```

Use zero for the smallest squared value if a null direction exists. A positive $\lambda$ makes the penalized matrix SPD in exact arithmetic. A tiny penalty can still leave it ill-conditioned. Ridge trades fit for smaller coefficients, changes the model and depends on feature units. Here the constant is explicitly penalized to match `fit_intercept=False` in the library comparisons. A separate unpenalized intercept is common.

### Conjugate gradient (CG)

For SPD $A$ start at $x_0=0$, with residual $r_0=b$ and direction $p_0=r_0$. Minimize $\tfrac12 x^TAx-b^Tx$ along a direction $p$. The directional derivative at $x+\alpha p$ is $-p^Tr+\alpha p^TAp$. For CG directions $p^Tr=r^Tr$ in exact arithmetic. This gives the step below.

```math
\begin{aligned}
\alpha_k &= (r_k^Tr_k)/(p_k^TAp_k),\\
x_{k+1}&=x_k+\alpha_kp_k,\qquad r_{k+1}=r_k-\alpha_kAp_k,\\
\beta_k &= (r_{k+1}^Tr_{k+1})/(r_k^Tr_k),\\
p_{k+1}&=r_{k+1}+\beta_kp_k.
\end{aligned}
```

The update builds directions conjugate under $A$. For the Cholesky example with $b=(8,12)^T$, $Ap_0=(56,76)^T$, so $\alpha_0=208/1360$. After one step $x$ is about $(1.224,1.835)$ and the residual norm is 0.679. The next step reaches $(1,2)$ within tolerance.

The exact arithmetic bound of $n$ steps can fail in floating point. The reference Python demo exhausted a 50-step budget with residual 0.0245 for tolerance $10^{-10}$. Our solver recomputes $b-Ax$ at a candidate stop and reports convergence separately from iteration count. A callable matrix-vector product permits sparse inputs. The caller must ensure symmetry and positive definiteness. Finding nonpositive curvature can disprove the assumption, but a few positive steps cannot certify it.

## 5. Visualization

The left plot uses costs as coordinates. The right plot uses batch size and observed time. Its vertical residuals have units of milliseconds.

![The exact intersection and a least-squares line through four measurements.](outputs/batch-fit.png)

Both panels below use identical axes and the same 0.01 ms perturbation. Nearly parallel lines make the inferred costs move substantially even though the plotted lines almost coincide.

![Two intersections move different distances under the same change in a timing.](outputs/sensitivity.png)

## 6. Build from scratch

The core needs only the standard library. Run these snippets with the lesson directory on the import path.

```python
from systems import classify, factor_lu, gaussian

a = [[1, 1], [1, 3]]
assert classify(a, [8, 14]) == (2, 2, "unique")
assert gaussian(a, [8, 14]) == [5, 3]
lu = factor_lu(a)
assert lu.solve([7, 15]) == [3, 4]
```

```python
import math
from fitting import least_squares, normal
from systems import apply, residual, transpose

a = [[1, k] for k in range(1, 5)]
b = [8, 12, 14, 17]
x = least_squares(a, b)
assert math.dist(x, normal(a, b)) < 1e-12
assert math.hypot(*apply(transpose(a), residual(a, x, b))) < 1e-12
```

## 7. Code explanation

- [systems.py](systems.py) uses exact rational elimination for classifying small integer systems. It separately copies real inputs for numerical elimination. Selecting the pivot by absolute magnitude handles negative entries. An augmented column moves with its row. For repeated solves a permutation vector stores the effect of $P$ without allocating a dense permutation matrix.
- [fitting.py](fitting.py) uses modified Gram-Schmidt for thin QR, Cholesky for the normal equations, and a callable operator for CG. QR rejects deficient columns. The single-row pseudoinverse and two-by-two condition routine are intentionally specialized.
- [main.py](main.py) compares exact, noisy and nearly redundant timings. Numbers are rounded only for display. [compare.py](compare.py) checks more general matrices and sparse operators against independent libraries.
- A shallow copy of a list of lists shares rows, similar to cloning the outer array of a Java `double[][]`. The row conversion here allocates each row separately. The `LU` dataclass carries factors and a solve method. A Java `UnaryOperator<double[]>` can play the role of the callable accepted by CG.
- The pivot threshold scales with the largest absolute coefficient, dimension and floating-point epsilon. It excludes the target column. It is a numerical policy that may reject a mathematically invertible but poorly scaled matrix. Small examples assume representable intermediate products. The exact classifier accepts integers only and may incur large rational operands.

| Method | Time | Auxiliary storage including factors |
| --- | --- | --- |
| Dense elimination or LU | $O(n^3)$, then $O(n^2)$ per LU solve | $O(n^2)$ |
| Dense Cholesky | About $n^3/3$ leading arithmetic operations | $O(n^2)$ here |
| Thin QR with $m\ge n$ | $O(mn^2)$ | $O(mn+n^2)$ |
| Normal equations | $O(mn^2+n^3)$ | $O(mn+n^2)$ including the transpose |
| Sparse CG | $O(k(\mathrm{nnz}+n))$ for $k$ steps | $O(n)$ beyond the operator |

For sparse CG, $\mathrm{nnz}$ counts stored nonzeros. A dense matrix-vector product costs $O(n^2)$ per step. For integer rank classification these floating-point costs do not describe growth of the integer numerators and denominators.

## 8. Execution

From the learning project root in Windows PowerShell, run the core example and tests. The [optional packages](requirements.txt) support comparisons and figures. The benchmark updates [timings.csv](outputs/timings.csv) before the plots are rebuilt. The checked-in measurements also work directly with the plotting script.

```powershell
$lab = '.\01-math-foundations\17-linear-systems'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B "$lab\compare.py"
& $python -B "$lab\benchmark.py"
& $python -B "$lab\figures.py"
& $python -B -m unittest discover -s $lab -v
```

### Core output

```text
Batch | setup=5 ms  item=3 ms  five items=20 ms
Reuse LU | times=[8, 14]  costs=[5.0, 3.0]
Reuse LU | times=[7, 15]  costs=[3.0, 4.0]
Exact | 2 rows  ranks=(2, 2)  unique
Exact | 2 rows  ranks=(1, 1)  infinite
Exact | 2 rows  ranks=(1, 2)  none
Exact | 4 rows  ranks=(2, 3)  none
One observation | minimum norm=4 ms per component
QR | costs=[5.5, 2.9]  predictions=[8.4, 11.3, 14.2, 17.1]
Residual | b - Ax=[-0.4, 0.7, -0.2, -0.1]  SSE=0.700  A^T r=[0.0, 0.0]
Normal | costs=[5.5, 2.9]
Course data | costs=[1.5, 1.6]
Cholesky | L=[[2.0, 0.0], [1.0, 2.0]]  x=[1.0, 2.0]
CG | steps=1  norm=0.679  converged=False  x=[1.22353, 1.83529]
CG | steps=2  norm=4.44e-15  converged=True  x=[1.0, 2.0]
Sensitivity | condition=402.008
Total=8.03  exact=[5.0, 3.0]  ridge=[3.9801, 3.99502]  ridge residual=0.02901
Total=8.04  exact=[4.0, 4.0]  ridge=[3.9801, 4.0]  ridge residual=0.02814
```

The first two exact times imply a five-item estimate of 20 ms. Using all four observations gives $5.5+2.9(5)=20$ ms as well. Equal predictions at this one size hide different slopes and intercepts.

### Independent checks

```text
Pivoted 3x3 | x=[3.0, -3.0, 3.0]  reused LU for 4 targets
100 SPD systems | Gaussian, LU, Cholesky, QR and log determinant verified
Course check | A^T b=[22.0, 63.0]  coefficients=[1.5, 1.6]
50x5 | normal, QR, SVD, lstsq and sklearn  max gap=5.11e-15
Condition | A=1.70275  A^T A=2.89936
Ridge | 8 sklearn checks with matching intercept policy
Pseudoinverse | inconsistent duplicate rows  x=[4.25, 4.25]
Nearly parallel | condition(A)=4.000e+10  condition(regularized Gram)=401.00
Total=8.0000000003  norm(x)=5.831  residual=0.000e+00  ridge norm=5.643  ridge residual=2.821e-02
Total=8.0000010003  norm(x)=14140.721  residual=4.725e-13  ridge norm=5.643  ridge residual=2.821e-02
CG dense | n=100  steps=21  residual=5.930e-09
CG sparse | n=1000  nonzeros=2998  steps=17  residual=8.337e-09
```

The 50-by-5 comparison uses synthetic noisy observations. The 100-dimensional experiment builds $BB^T+100I$ and stops at absolute residual norm $10^{-8}$. The second uses a tridiagonal operator with diagonal 4 and adjacent entries -1. Both are SPD. The second avoids dense storage.

All 55 [direct and rank tests](tests/test_systems.py) and [fit and iteration tests](tests/test_fitting.py) passed with site packages enabled and disabled. These include pivot swaps after earlier multipliers, nonfinite inputs, scaled systems, contradictory wide equations, deficient columns, zero residuals and early termination.

### Timing experiment

[benchmark.py](benchmark.py) compares factorization plus one solve on the same seeded SPD input at each size, with BLAS limited to one thread. Conversion to Python lists and residual verification are outside the timer. The Python solvers include input checks and copies. Each method runs three times. The CSV stores both best and median time and the worst relative residual.

![Median elapsed milliseconds on logarithmic axes for Python LU, Python Cholesky and NumPy solve.](outputs/benchmark.png)

At size 500, median times were 6,363.00 ms for Python LU, 3,400.69 ms for Python Cholesky and 16.96 ms for NumPy solve. The measured ratio of the first two was about 1.87. At size 10, LU was slightly faster. Operation counts alone do not predict wall time. The NumPy comparison also changes the implementation language and memory layout. Timings vary across runs.

## 9. Production approach

Use [NumPy solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) for a square full-rank system. Prefer [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) when fitting inconsistent measurements. Review its rank and singular values. Compute an explicit [pseudoinverse](https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html) only when that operator is needed. For a repeated square solve, reuse [SciPy LU factors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_solve.html).

For difficult fits prefer a robust QR or SVD implementation. Check [conditioning](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html) against expected measurement noise. Validate any [ridge penalty](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) and intercept treatment. With large sparse SPD systems, [SciPy CG](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html) accepts a matrix or linear operator and exposes convergence information. A suitable preconditioner can reduce the number of iterations. See the [solver selection guide](outputs/solver-guide.md).

## 10. Real world applications

A Java service can collect workload features and times, while a separate fitting job estimates coefficients. Version the feature order and units beside the coefficients. Check residuals on unseen workloads before setting a batch policy. If almost all traffic has the same size, measure a distinct size before trying to infer the two costs. Real services may need several workload regimes and tail latency monitoring.

Linear regression uses this fitting geometry. Gaussian process inference can reuse an SPD factor for a solve and log determinant. A neural layer with fixed weights evaluates a matrix product plus a bias. Recovering unknown weights from examples is a separate inverse problem.

### Course alignment

The [course](https://aiengineeringfromscratch.com/phase/math-foundations) and [indexed lesson](https://aiengineeringfromscratch.com/lesson?path=phases%2F01-math-foundations%2F17-linear-systems) identify this as lesson 17. The pinned [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems/docs/en.md), [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems/code/linear_systems.py), [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems/code/linear_systems.ts), [Julia](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems/code/linear_systems.jl) and [solver guidance](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems/outputs/prompt-linear-solver.md) supplied the scope. This lab adds explicit rank counterexamples, the arithmetic correction above, a true-residual stopping check and a separate sparse run.

[Previous · Sampling Methods](../16-sampling-methods/README.md) · [Next · Convex Optimization](../18-convex-optimization/README.md)
