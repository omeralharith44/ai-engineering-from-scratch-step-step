# 11 · Singular Value Decomposition

[Phase 01](../../ROADMAP.md#phase-01) · [Run the lab](main.py) · [Power iteration](svd.py) · [Gram matrix](gram.py) · [Library checks](compare.py) · [Experiments](experiments.py) · [Decision guide](outputs/skill-svd.md)

## 1. The problem

[Lesson 10](../10-dimensionality-reduction/README.md) reduced two latency readings to one score. The first component captured 90% of the variance, yet two requests with different slower servers received the same score. Where did the lost information go?

We can write the latency table as two simpler tables. One tracks the common load. The other records the difference between the servers. Keeping one and dropping the other gives exactly the previous projection. Singular value decomposition (SVD) constructs this kind of representation for **any finite real matrix**, including rectangular and rank-deficient ones.

This lab asks three practical questions. How much space do the factors consume? When does dropping a direction improve a measurement? How can we solve inconsistent equations without inverting a square matrix?

## 2. The concept

A matrix $A$ with $m$ rows and $n$ columns accepts an input vector with $n$ entries and produces an output with $m$ entries. A rectangular matrix changes the dimension, so the ordinary equation $Av=\lambda v$ cannot even match shapes. SVD gives each input direction $v_i$ a corresponding output direction $u_i$.

```math
Av_i=\sigma_i u_i,\qquad A=U\Sigma V^T
```

The index $i$ pairs the directions. The singular value $\sigma_i$ is a nonnegative scale. The columns of $V$ describe input directions, the columns of $U$ describe output directions, and the diagonal of the rectangular matrix $\Sigma$ holds the scales in descending order. A zero singular value removes that direction. The superscript $T$ exchanges rows and columns.

Read the multiplication from right to left when applying it to a column vector.

1. $V^T x$ expresses the input in the right singular basis.
2. $\Sigma$ stretches each coordinate independently and accounts for the change in dimension.
3. $U$ expresses the result in the original output coordinates.

Full $U$ and $V$ are orthogonal. Their columns have unit length and pairwise dot product zero, so $U^TU=I_m$ and $V^TV=I_n$, where $I$ is the identity. These changes of basis preserve lengths and may include reflections. The scaling stage changes lengths.

## 3. Under the hood

Let $p=\min(m,n)$ and $r$ be the number of positive singular values in exact arithmetic. This $r$ is the matrix rank. Numerical routines decide which small values count as zero using a tolerance.

| Form | U | Diagonal factor | V transpose | What it keeps |
|---|---|---|---|---|
| Full | $m\times m$ | $m\times n$ | $n\times n$ | Complete bases including null spaces |
| Reduced | $m\times p$ | $p\times p$ | $p\times n$ | All $p$ paired directions |
| Compact | $m\times r$ | $r\times r$ | $r\times n$ | Only positive directions |
| Truncated | $m\times k$ | $k\times k$ | $k\times n$ | First $k$ directions, $k\le r$ |

For a 4 by 2 matrix of rank two, a full decomposition uses shapes (4, 4), (4, 2) and (2, 2). The compact shapes are (4, 2), (2, 2) and (2, 2). Both reconstruct the same matrix. Libraries usually store only the diagonal entries as a vector.

### Two ways to find these factors

**Power iteration.** Start with a nonzero unit vector $v$. Multiply by $A$ and then $A^T$, normalizing along the way. This has the direction of $A^TAv$. Repeating strengthens the contribution of the largest singular value. If the two largest are distinct, the second-to-first coefficient ratio shrinks by $(\sigma_2/\sigma_1)^2$ per iteration, provided the start sees the first direction. Closely spaced values can make this slow. An exactly perpendicular start can miss the leading direction entirely.

After convergence, take $\sigma=\lVert Av\rVert_2$ and $u=Av/\sigma$ for a positive scale. Subtract $\sigma uv^T$ from the residual. This step is called **deflation**. Repeat on the remaining matrix.

**Gram eigendecomposition.** Multiply the factorization by its transpose in the two possible orders. Orthogonality cancels the inner pair.

```math
\begin{aligned}
A^T A&=V\Sigma^TU^TU\Sigma V^T=V(\Sigma^T\Sigma)V^T\\
AA^T&=U\Sigma V^TV\Sigma^TU^T=U(\Sigma\Sigma^T)U^T
\end{aligned}
```

Thus $A^T A$ gives the right directions and $AA^T$ gives the left directions. Both have the same positive eigenvalues $\lambda_i=\sigma_i^2$. The Gram matrix is positive semidefinite because $x^T A^TAx=\lVert Ax\rVert_2^2\ge0$. Solve one symmetric eigenproblem, take nonnegative square roots, then recover the matching left directions using $Av_i/\sigma_i$. Complete the orthonormal bases separately when full shapes are needed. Never divide by a zero singular value.

## 4. Mathematics

### The latency table, reconstructed one layer at a time

Each column has mean 10 ms. Subtract that mean from each original row. The centered matrix $A$ and its Gram matrix $G$ are

```math
X=\begin{bmatrix}6&8\\8&6\\12&14\\14&12\end{bmatrix},
\qquad
A=\begin{bmatrix}-4&-2\\-2&-4\\2&4\\4&2\end{bmatrix},
\qquad
G=A^T A=\begin{bmatrix}40&32\\32&40\end{bmatrix}.
```

The first diagonal entry is $16+4+4+16=40$. The off-diagonal entry is $8+8+8+8=32$. The second diagonal is also 40. The two natural directions come from adding or subtracting the columns.

```math
G\begin{bmatrix}1\\1\end{bmatrix}
=\begin{bmatrix}72\\72\end{bmatrix},
\qquad
G\begin{bmatrix}1\\-1\end{bmatrix}
=\begin{bmatrix}8\\-8\end{bmatrix}
```

Divide each input direction by $\sqrt{1^2+1^2}=\sqrt2$ to make it unit length. Then take the square root of its eigenvalue.

```math
\begin{aligned}
v_1&=(1,1)^T/\sqrt2, &\sigma_1&=\sqrt{72}=6\sqrt2\approx8.485281\\
v_2&=(1,-1)^T/\sqrt2, &\sigma_2&=\sqrt8=2\sqrt2\approx2.828427
\end{aligned}
```

For the first left direction, add each row's two entries and divide by $\sqrt2$. For the second, subtract the second entry from the first. Divide each resulting vector by the corresponding singular value.

```math
\begin{aligned}
u_1&=\frac{(-6,-6,6,6)^T}{\sqrt2\,(6\sqrt2)}
=\tfrac12(-1,-1,1,1)^T\\
u_2&=\frac{(-2,2,-2,2)^T}{\sqrt2\,(2\sqrt2)}
=\tfrac12(-1,1,-1,1)^T
\end{aligned}
```

The compact factors are therefore

```math
U_r=\frac12\begin{bmatrix}-1&-1\\-1&1\\1&-1\\1&1\end{bmatrix},
\quad
\Sigma_r=\begin{bmatrix}6\sqrt2&0\\0&2\sqrt2\end{bmatrix},
\quad
V_r^T=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
```

An **outer product** multiplies a column by a row. An $m$-entry column times an $n$-entry row produces an $m\times n$ matrix. Every column is a multiple of the same vector, so a nonzero outer product has rank one. Here the first layer's top-left entry is $(6\sqrt2)(-1/2)(1/\sqrt2)=-3$. The second layer contributes $(2\sqrt2)(-1/2)(1/\sqrt2)=-1$.

```math
A=\underbrace{\begin{bmatrix}-3&-3\\-3&-3\\3&3\\3&3\end{bmatrix}}_{\sigma_1u_1v_1^T}
+\underbrace{\begin{bmatrix}-1&1\\1&-1\\-1&1\\1&-1\end{bmatrix}}_{\sigma_2u_2v_2^T}
```

For request one, adding only the mean to the first layer gives $(7,7)$. Add the second layer's $(-1,1)$ to recover $(6,8)$. Request two gets the opposite correction. This is the exact information that disappeared in the previous lab.

A simultaneous sign reversal of $u_i$ and $v_i$ leaves their product unchanged. Equal singular values also allow rotations inside the tied subspace. Compare reconstructed matrices or subspaces when checking two solvers.

### Why this gives PCA

For $m$ observed rows, the sample covariance is $C=A^TA/(m-1)$ when $A$ is column-centered. Its eigenvectors are the right singular vectors. Its eigenvalues are the component variances. The projected scores are $AV_k=U_k\Sigma_k$.

```math
\mathrm{Var}(PC_1)=\frac{72}{4-1}=24,\qquad
\mathrm{Var}(PC_2)=\frac{8}{4-1}=\frac83
```

This recovers the exact variances from [Lesson 10](../10-dimensionality-reduction/README.md). An uncentered SVD is valid for the original matrix. Its energy can include a large mean, so the fraction retained has a different interpretation.

### Rank, energy and optimal error

The Frobenius norm $\lVert A\rVert_F$ is the square root of the sum of all squared entries. The squared norm is often called energy. Orthogonality makes different rank-one layers perpendicular in the sum-of-entry-products sense. Their squared norms add.

```math
\lVert A\rVert_F^2=\sum_i\sigma_i^2,\qquad
E_k=\frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_{i=1}^{r}\sigma_i^2},\qquad
A_k=\sum_{i=1}^k\sigma_i u_i v_i^T
```

The Eckart–Young–Mirsky theorem says that among matrices of rank at most $k$, this truncation minimizes Frobenius and spectral error. The Frobenius error combines all discarded directions. Spectral error measures the largest remaining stretch of any unit input.

```math
\lVert A-A_k\rVert_F=\sqrt{\sum_{i>k}\sigma_i^2},
\qquad
\frac{\lVert A-A_k\rVert_F}{\lVert A\rVert_F}=\sqrt{1-E_k},
\qquad
\lVert A-A_k\rVert_2=\sigma_{k+1}
```

Take the next singular value as zero when none remain. For the latency example, total energy is $72+8=80$. Rank one keeps $72/80=90\%$. The absolute Frobenius error is $\sqrt8=2.828427$, relative error is $\sqrt{0.1}=31.62\%$, and mean squared error is $8/(4\times2)=1$. A 10% loss of squared energy differs from a 10% relative norm error.

Three related diagnostics are the spectral norm $\sigma_1$, nuclear norm $\sum_i\sigma_i$ and, for a square matrix, absolute determinant $\prod_i\sigma_i$ including zeros. For the geometric example below they are 4, 6 and 8 respectively.

### The pseudoinverse and least squares

A rectangular matrix has no ordinary two-sided inverse. The Moore–Penrose pseudoinverse $A^+$ reverses each positive scaling on its corresponding direction and sends unsupported directions to zero. It has shape $n\times m$.

```math
A^+=V_r\Sigma_r^{-1}U_r^T
=\sum_{i=1}^r\frac{1}{\sigma_i}v_i u_i^T,\qquad
x=A^+b
```

For a target $b$, first compute its coefficients $u_i^Tb$ in the output basis. Divide each by $\sigma_i$ and use $v_i$ to return to input coordinates. Any component of $b$ outside the column space is unreachable. Any added null-space vector changes the solution length without changing the fitted observations. The pseudoinverse therefore gives the smallest-length solution among all least-squares minimizers.

Fit the line $y=ax+c$ to $(1,3),(2,5),(3,6)$. The first slope between consecutive points is 2 and the second is 1, so one line cannot fit exactly. Let $D$ be the design matrix and $b$ the observed values.

```math
D=\begin{bmatrix}1&1\\2&1\\3&1\end{bmatrix},
\quad b=\begin{bmatrix}3\\5\\6\end{bmatrix},
\quad
D^+=\begin{bmatrix}-1/2&0&1/2\\4/3&1/3&-2/3\end{bmatrix}
```

The first row gives $a=-3/2+0+6/2=1.5$. The second gives $c=4+5/3-4=5/3$. Predicted minus observed equals $(1/6,-1/3,1/6)$. The squared errors sum to $1/36+1/9+1/36=1/6$. The residual is perpendicular to both columns of $D$. Its entries sum to zero and the weighted sum $1/6-2/3+3/6$ is zero.

For the single equation $x+y=6$, every pair $(3+t,3-t)$ fits. The squared length is $18+2t^2$, so the shortest solution is $(3,3)$. Both cases use the same solver.

### A small scale can amplify noise

For full column rank, the 2-norm condition number is $\kappa_2(A)=\sigma_1/\sigma_n$. The Gram eigenvalues are squared, hence $\kappa_2(A^TA)=\kappa_2(A)^2$. A diagonal matrix with scales 1000, 1 and 0.001 has condition number one million. Its Gram matrix reaches one trillion. A perturbation of 0.002 aligned with the last output becomes $0.002/0.001=2$ in the solution. A relative cutoff of $10^{-5}$ against 1000 sets the threshold at 0.01 and discards the 0.001 direction. This can reduce noise or erase a real signal. Choose it using the application's error scale.

## 5. Visualization

![A point on a unit circle moves through a basis change, anisotropic scaling and an output basis change](outputs/geometry.png)

Take $B=\begin{bmatrix}3&1\\1&3\end{bmatrix}$, a symmetric positive definite example. Choose $U=V$ with columns $(1,1)^T/\sqrt2$ and $(-1,1)^T/\sqrt2$. The singular values are 4 and 2. Starting with $(1,0)^T$, the input basis produces $(1,-1)^T/\sqrt2$. Scaling gives $(4,-2)^T/\sqrt2$. The output basis produces $((4+2)/2,(4-2)/2)^T=(3,1)^T$. This agrees with the first column of $B$. A unit circle becomes an ellipse with semi-axis lengths 4 and 2.

## 6. Build from scratch

Both small solvers use only the Python standard library. From the lesson directory, the calls look like this.

```python
from gram import gram_svd
from main import LATENCY, center
from svd import power_svd

mean, a = center(LATENCY)
model = power_svd(a)
first_layer = model.reconstruct(1)
all_layers = model.reconstruct()
u, sigma, vt = gram_svd(a).full()
```

[svd.py](svd.py) applies the matrix and its transpose without storing a Gram matrix. This still has the convergence behavior of power iteration on the squared spectrum. [gram.py](gram.py) explicitly constructs the Gram matrix and diagonalizes it using plane rotations. Both return compact factors and support expanding to a full orthonormal basis.

Trace the first iteration on the unscaled latency example. Start from $v=(1,0)^T$. Multiplication by $A$ selects $(-4,-2,2,4)^T$. Multiplying back by $A^T$ gives $(40,32)^T$. Its length is $\sqrt{40^2+32^2}=\sqrt{2624}$. Normalizing gives $(0.780869,0.624695)^T$. Subsequent steps approach $(0.707107,0.707107)^T$. The ratio of the competing eigenvalues is $8/72=1/9$. Once the common load has been removed, the second component explains the remaining difference.

## 7. Code explanation

- `shape` rejects empty, ragged and nonfinite data. `scale_input` divides the entire matrix by its largest absolute entry and later rescales the singular values. A common positive multiplier preserves directions.
- `leading` tries every coordinate vector on this small example and keeps the largest converged stretch. This covers a start lying in a null space or perpendicular to the main direction. An iteration limit raises an explicit error for slow convergence.
- `orthogonal_part` subtracts projections onto the previously found axes twice to limit drift. `power_svd` then subtracts the new outer product from the residual. The default numerical cutoff is relative to the largest singular value, bounded below by a dimension-dependent floating-point floor.
- `Factors.left[i]` stores $u_i$ as a tuple and `right[i]` stores $v_i$. The full matrix $U$ needs those vectors as columns. The rows of $V^T$ already have the desired orientation. `complete` extends the retained vectors with perpendicular unit directions. The zero matrix has rank zero and a zero pseudoinverse. Its retained energy fraction is undefined.
- `Factors.reconstruct(k)` loops over output positions and sums `values[t] * left[t][i] * right[t][j]`. A rank of zero produces an all-zero centered estimate. Restoring the training mean then predicts that mean for every row.
- `gram_svd` uses the [Jacobi idea from Lesson 10](../10-dimensionality-reduction/pca.py) with explicit change-of-basis products for clarity. It checks the norm of each mapped vector before accepting a small positive eigenvalue. An ill-conditioned Gram matrix can still lose an entire direction.
- `Factors.solve` forms the pseudoinverse to illustrate the formula. For one large solve, use a least-squares routine or multiply the factors directly. A higher cutoff solves a truncated problem.
- In Python `@` on NumPy arrays denotes matrix multiplication, while `*` multiplies entries with broadcasting. A Java implementation with `double[][]` needs explicit size checks and a loop or library call. A frozen dataclass containing tuples protects the factors against ordinary mutation. A Java record containing arrays still needs defensive copies.

### Computational cost

Let $t$ be the iteration budget per seed, $k$ the number of retained directions and $p=\min(m,n)$. Sizes below exclude the supplied input.

| Operation | Time | Extra storage |
|---|---:|---:|
| One pair of matrix-vector products | O(mn) | O(m+n) given a transpose or a transposed multiply |
| Teaching power method, all n starts per layer | O(ktmn²) | O(mn+n²+k(m+n)) |
| Build the Gram matrix | O(mn²) | O(n²) |
| Explicit teaching rotations | O(n³) per rotation | O(n²) |
| Dense reduced library SVD, typical | O(mnp) | Factors use O((m+n)p) |
| Store a rank-k approximation | O(k(m+n)) to copy | k(m+n+1) numbers |
| Rebuild all entries from k layers | O(mnk) | O(mn) output |
| Apply k stored layers to one input | O(k(m+n)) | O(k+m) scores and output |

The explicit rotation code has a cap of $50n^2$ rotations. It deliberately multiplies dense basis matrices. It is intended for small examples. Asking for full bases adds $m^2+n^2$ storage. Slicing a full library result reduces retained storage but still pays for the decomposition.

## 8. Execution

From the learning project root in Windows PowerShell, run the core and the tests.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\11-singular-value-decomposition'
& $python -B -S "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
```

The core prints the following. Values shown as zero at six decimals can contain tiny numerical residuals.

```text
Centered latency table | 4 x 2
Mean: (10.0, 10.0)
Gram matrix: ((40.0, 32.0), (32.0, 40.0))
Axis 1: sigma=8.485281  sample variance=24.000000  cumulative energy=90.00%
Axis 2: sigma=2.828427  sample variance=2.666667  cumulative energy=100.00%
Rank 1 with training mean restored
(7.0, 7.0)
(7.0, 7.0)
(13.0, 13.0)
(13.0, 13.0)
k=0  Frobenius error=8.944272  MSE=10.000000  factor entries=0
k=1  Frobenius error=2.828427  MSE=1.000000  factor entries=7
k=2  Frobenius error=0.000000  MSE=0.000000  factor entries=14
Full Gram reconstruction error=4.44e-16

Three measurements, two unknowns
Slope=1.500000  intercept=1.666667
Fit: (3.166667, 4.666667, 6.166667)
Residual: (0.166667, -0.333333, 0.166667)
Sum of squared errors=0.166667
Minimum-norm solution to x + y = 6: (3.0, 3.0)

Sensitivity | singular values 1000, 1 and 0.001
Condition of A=1e+06  condition of Gram=1e+12
Last coordinate from target 0.002: 2.000000
Last coordinate with rtol=1e-5: 0.000000
```

The first layer stores four left entries, two right entries and one scale. Recovering original latencies also requires two means. Nine numbers exceed the eight original entries. A smaller rank alone does not guarantee a smaller representation.

The [factor tests](tests/test_svd.py) and [solver tests](tests/test_solve.py) passed with and without site packages. The 42 checks cover full and compact shapes, both singular-vector equations, orthogonality, tied values, rank deficiency, scale changes, numerical cutoffs, reconstruction errors, convergence and all four Moore–Penrose identities.

## 9. Production approach

The [comparison](compare.py), [experiments](experiments.py) and [figures](figures.py) use the optional [dependencies](requirements.txt). Install them in the project environment only if missing. The verified [Lesson 10 data loader](../10-dimensionality-reduction/dataset.py) reuses the MNIST archive when available. The other commands run locally. Generated numerical arrays and plotting caches stay in the ignored `.cache` directory.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B -S ".\01-math-foundations\10-dimensionality-reduction\dataset.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\experiments.py"
& $python -B "$lab\figures.py"
```

For real arrays, [NumPy's reduced SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) returns `u`, the one-dimensional vector `s` and `vt`. Scaling columns of U by the corresponding singular values avoids constructing a dense diagonal matrix.

```python
import numpy as np

u, s, vt = np.linalg.svd(a, full_matrices=False)
k = 1
estimate = (u[:, :k] * s[:k]) @ vt[:k]
```

The local comparison uses the same seeded 6 by 4 matrix as the course and also tests its transpose. Spectrum gap here denotes the maximum absolute difference between computed and library singular values. Each truncation was checked against its optimal error. The program checks both the PCA directions and the sample variances.

```text
Reference shape (6, 4) | singular values [3.492549 2.324086 1.927862 1.007938]
 power: rebuild=1.63e-13  spectrum gap=4.44e-16
  gram: rebuild=9.86e-16  spectrum gap=4.44e-16
 NumPy: rebuild=2.32e-15
Reference shape (4, 6) | singular values [3.492549 2.324086 1.927862 1.007938]
 power: rebuild=2.01e-13  spectrum gap=8.88e-16
  gram: rebuild=2.20e-15  spectrum gap=8.88e-16
 NumPy: rebuild=2.11e-15
Three least-squares systems and centered PCA agree.
Weak direction: direct sigma=5.000e-09  smallest Gram eigenvalue=0.000e+00
```

For the sensitive matrix with rows $(1,1)$ and $(1,1+10^{-8})$, direct SVD finds a small nonzero direction. The smallest eigenvalue of the explicit Gram matrix rounded to zero in this run. This illustrates how squaring singular values can consume precision. A smaller reconstruction residual on one well-conditioned problem cannot establish a generally more accurate solver.

Use [numpy.linalg.lstsq](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) for a dense solve. For a large sparse document matrix, consider [TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) or a sparse solver that computes only the requested directions. For a large dense matrix with few desired directions, compare randomized approximations against the target task. For ratings with many unknown cells, fit factors on observed entries with an appropriate missing-data objective.

## 10. Real-world applications

### Compression of one grayscale image

The previous lesson treated each flattened digit as a row of a dataset. Here the first 48 [MNIST](https://keras.io/api/datasets/mnist/) training scans form **one** grayscale sheet with six rows and eight columns of digits. Its shape is $(6\times28,8\times28)=(168,224)$. It is factored directly without centering. The individual digit labels play no part.

![Original digit sheet and reconstructions from one through 100 rank-one terms](outputs/compression.png)

```text
Image | 168 by 224 | 37632 pixels | k95=34
  k   entries   count ratio  float32/uint8   energy  relative error
  1       393        1.04%         4.18%   43.49%      75.17%
  5      1965        5.22%        20.89%   59.96%      63.28%
 10      3930       10.44%        41.77%   73.17%      51.80%
 25      9825       26.11%       104.43%   91.21%      29.65%
 50     19650       52.22%       208.86%   98.13%      13.67%
100     39300      104.43%       417.73%   99.91%       3.04%
Max strictly smaller rank: same precision=95, float32 vs uint8=23
```

A rank-$k$ representation stores $mk$ entries for the left directions, $k$ scales and $nk$ entries for the right directions. Divide $k(m+n+1)$ by $mn$ to compare scalar counts. For rank 25, $25(168+224+1)=9825$ entries. Their float32 arrays occupy $9825\times4=39300$ bytes, compared with 37632 bytes for the original uint8 pixels. Rank 23 is the largest rank that saves raw bytes at these precisions. The plotted errors use float64 values before clipping. The measured float32 errors agree within one millionth. File formats, headers and entropy codecs are excluded.

At rank 10 many strokes run together. At 25 most shapes are identifiable in this sheet but streaks remain. Rank 50 is the first displayed reconstruction I would use for a clean visual preview. It costs more raw bytes than the input under the stated precision choice. Digit recognition would require a separate task metric.

### Recovering missing ratings

The synthetic 10 by 8 matrix hides two observations in each row before computing any means. Fill unknown entries with that row's visible mean, then estimate the complete matrix using three layers. A completely empty row falls back to the observed global mean. Reject an entirely unknown matrix.

```text
Ratings | 10 by 8 | 20 hidden | rank 3
Hidden MAE: row means=0.5733  SVD=0.4442
Outside [1, 5]=0  maximum observed change=0.3818
Row 0, item 1: estimate=3.724  hidden=3.9
Row 0, item 6: estimate=2.964  hidden=2.6
Row 1, item 0: estimate=3.883  hidden=4.3
```

![Twenty hidden entries compared with rank-three predictions and known original ratings](outputs/ratings.png)

Mean absolute error averages the absolute differences on the 20 withheld cells. SVD reduced this error on the example. A filled-in estimate can move known values and can leave the valid rating range, so the experiment reports both checks. The result is a small baseline under synthetic missingness. Test ranking quality and cold-start behavior separately before using a recommender.

### Latent Semantic Analysis

The 100 by 50 matrix contains synthetic term counts. Five words carry the signal for each of three topics. Other entries contain low background counts. With documents in rows, $A V_3=U_3\Sigma_3$ yields three coordinates per document. A query row $q$ uses $qV_3$ in the same basis. Cosine similarity is the dot product of normalized vectors. Self-matches are excluded.

```text
LSA | 100 documents by 50 terms
First four singular values: [59.66  54.344 52.978 10.838]
Same topic for closest other document: 100/100
Query 'queue worker': closest row=98  topic=Scheduling
```

![Document coordinates in three dimensions and the first twelve singular values](outputs/topics.png)

The sharp drop after the third singular value is consistent with the constructed topics. Labels are used only to evaluate and color the map. This deliberately simple example demonstrates co-occurrence. It cannot measure performance on natural language or establish that individual axes have unique semantic names.

### Denoising and the target of the error

Start with a 50 by 40 rank-three signal with singular values 60, 22 and 6. Add the same seeded Gaussian noise pattern scaled by four different standard deviations. For every noisy input, reconstruct ranks one through forty. Compare each estimate to the **clean** matrix held back for this controlled experiment.

```text
Noise study | 50 by 40 | clean rank 3 | k from 1 through 40
Noise    best k    error vs clean    noisy error
  0.1       3            0.0255         0.0701
  0.5       3            0.1350         0.3505
  1.0       2            0.2459         0.7011
  2.0       1            0.4810         1.4022
```

![Error against the original clean signal and the rank that minimizes it at each noise level](outputs/denoising.png)

More terms always improve or preserve the approximation to the observed noisy input. They can make recovery of the clean signal worse. The optimal ranks here depend on the chosen spectrum and one noise realization. Production systems rarely know the clean target, so choose ranks on validation data or independent measurements. A singular-value gap is evidence to investigate rather than a universal cutoff.

### Reference scope

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/singular-value-decomposition), [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/11-singular-value-decomposition/docs/en.md), [Python implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/11-singular-value-decomposition/code/svd.py) and [Julia implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/11-singular-value-decomposition/code/svd.jl) use the same factorization. The Python scratch function returns V, while NumPy returns its transpose for real data. The notes give a fixed-iteration sketch. The runnable reference adds convergence and small-norm guards. This lab includes a second full Gram route and checks null spaces, both orientations of a rectangular example, and byte counts at different precisions. It uses a real digit sheet in place of the demonstration's synthetic wave pattern.

[Previous · Dimensionality Reduction — PCA, t-SNE, UMAP](../10-dimensionality-reduction/README.md) · [Next · Tensor Operations](../12-tensor-operations/README.md)
