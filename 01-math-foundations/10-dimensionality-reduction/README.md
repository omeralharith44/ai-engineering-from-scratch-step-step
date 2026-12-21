# 10 · Dimensionality Reduction — PCA, t-SNE and UMAP

[Phase 01](../../ROADMAP.md#phase-01) · [Small lab](main.py) · [PCA](pca.py) · [Neighbors](neighborhoods.py) · [MNIST](compare.py) · [Maps](maps.py) · [Decision guide](outputs/skill-dimensionality-reduction.md)

## 1. The problem

A service records two times in milliseconds for every request. One measures server A and the other measures server B. Storing one number per request would halve the number of measurements. The monitoring team wants to track overall load. The routing team wants to know which server was slower.

| Request | A | B | Slower server |
|---|---:|---:|---|
| 1 | 6 | 8 | B |
| 2 | 8 | 6 | A |
| 3 | 12 | 14 | B |
| 4 | 14 | 12 | A |

The first pair has the same mean of 7 ms. The second pair has the same mean of 13 ms. Averages capture a large change in load and erase the answer needed for routing. The best single principal component will make exactly this tradeoff.

This distinction matters on real data. A handwritten digit has 28 × 28 = 784 pixel values. Reconstructing it, recognizing it and drawing a map of similar images are three different goals.

## 2. The concept

A dimension is one coordinate used to describe a point. A row of 784 numbers is one point in 784-dimensional space. Its *intrinsic* dimension can be smaller if changes in those numbers are linked. For example, two coordinates locate a point on a sheet even when the sheet bends through three-dimensional space. Such a locally lower-dimensional surface is called a manifold.

Adding unrelated columns can dilute a useful distance signal. Several effects contribute to the **curse of dimensionality**.

- If each coordinate has ten bins, $d$ coordinates create $10^d$ cells. Moving from two to twenty coordinates multiplies the number of cells by $10^{18}$. This estimate applies to the specified grid. Real data may occupy only a small part of it.
- Excluding a boundary strip of width 0.1 on both sides of every coordinate leaves a fraction $0.8^d$ of a unit cube. Only about $2.04\times10^{-10}$ remains at 100 dimensions.
- In an independent uniform cloud, squared distance from the center adds many bounded contributions. The mean grows with $d$, while the standard deviation grows with $\sqrt d$. The relative spread therefore shrinks. In the seeded demonstration the farthest-to-nearest ratio among 200 points falls from 12.6485 at two dimensions to 1.0820 at 1,000. Structured data and a suitable distance can still give useful neighbors.

**Principal Component Analysis (PCA)** chooses mutually perpendicular axes through the mean. Each successive axis captures as much remaining variance as possible. Rotating to the full set preserves the centered points. Dropping axes is the lossy step. A component mixes columns. Feature selection keeps a subset of the original columns.

**Kernel PCA** uses similarities to find nonlinear coordinates. **t-SNE** and **UMAP** build maps by trying to keep neighboring observations together. Their map coordinates have no fixed interpretation as latency or pixel values.

## 3. Under the hood

A sample matrix $X$ has $n$ rows and $d$ columns. We want $k$ numbers per row. In formulas the basis $W_k$ has one direction per **column**. In [pca.py](pca.py) the same directions are stored as **rows** for convenient dot products.

```mermaid
flowchart LR
    A[Training rows] --> B[Learn column means]
    B --> C[Center training rows]
    C --> D[Sample covariance]
    D --> E[Sort principal axes by variance]
    E --> F[Keep k axes]
    G[New rows] --> H[Subtract training means]
    B --> H
    H --> I[Project onto the saved axes]
    F --> I
    I --> J[Scores]
    J --> K[Approximate reconstruction]
    J --> L[Downstream model]
```

| Quantity | Shape | Meaning |
|---|---|---|
| $\mu$ | $1\times d$ | Training column means |
| $X_c$ | $n\times d$ | Each row minus the same mean |
| $C$ | $d\times d$ | Sample covariance |
| $W_k$ | $d\times k$ | Kept directions |
| $Z$ | $n\times k$ | Projected coordinates, also called scores |
| $\hat X$ | $n\times d$ | Reconstruction in original units |

Two failure modes are easy to miss. First, using the mean of an incoming one-row request would turn the entire row into zeros. Save the training mean. Second, changing a latency column from seconds to milliseconds multiplies its variance by a million. Decide whether to standardize using training statistics. The latency columns here use the same units. The digits use a common scale of 0 to 1.

## 4. Mathematics

### Centering and sample covariance

Both column sums are 40, so both means are $40/4=10$. Subtract $(10,10)$ from every observation. For example, $(6,8)-(10,10)=(-4,-2)$.

```math
X_c=\begin{bmatrix}
-4&-2\\
-2&-4\\
2&4\\
4&2
\end{bmatrix}
```

Variance measures squared movement within one column. Covariance measures how columns move together. Positive products come from deviations with the same sign. The transpose $T$ turns columns into rows for dot products. Estimating the mean makes the centered deviations sum to zero, leaving $n-1$ independent deviations per column. The sample covariance uses that divisor.

```math
\begin{aligned}
C_{AA}&=\frac{16+4+4+16}{3}=\frac{40}{3}\\
C_{BB}&=\frac{4+16+16+4}{3}=\frac{40}{3}\\
C_{AB}=C_{BA}&=\frac{8+8+8+8}{3}=\frac{32}{3}\\
C&=\frac{X_c^T X_c}{n-1}=\frac13\begin{bmatrix}40&32\\32&40\end{bmatrix}
\end{aligned}
```

### Why the eigenvectors give the axes

A unit vector $u$ has length one. The score of a centered row $x$ on that axis is the dot product $x\cdot u$. A unit-length constraint prevents an arbitrary increase in variance by stretching the axis. Centered scores have mean zero, so their sample variance is the sum of squared scores divided by $n-1$.

```math
\mathrm{Var}(X_cu)=\frac{(X_cu)^T(X_cu)}{n-1}=u^T C u
```

This expression is nonnegative for every $u$ because it is a sum of squares divided by a positive number. The covariance matrix is symmetric, so we can choose an orthonormal eigenbasis. From [Lesson 03](../03-matrix-transformations/README.md), $Cv_i=\lambda_i v_i$ means that direction $v_i$ is scaled by eigenvalue $\lambda_i$. Write $u=\sum_i a_i v_i$ with $\sum_i a_i^2=1$. Cross terms vanish because different basis vectors are perpendicular. Then $u^TCu=\sum_i a_i^2\lambda_i$. A weighted average of the eigenvalues cannot exceed the largest eigenvalue. Its eigenvector achieves that bound.

For these two columns, the sum and difference directions are especially simple.

```math
\begin{aligned}
C\begin{bmatrix}1\\1\end{bmatrix}
&=\frac13\begin{bmatrix}72\\72\end{bmatrix}
=24\begin{bmatrix}1\\1\end{bmatrix}\\
C\begin{bmatrix}1\\-1\end{bmatrix}
&=\frac13\begin{bmatrix}8\\-8\end{bmatrix}
=\frac83\begin{bmatrix}1\\-1\end{bmatrix}
\end{aligned}
```

Each direction has length $\sqrt{1^2+1^2}=\sqrt2$. Divide each by that length to obtain $v_1=(1,1)/\sqrt2$ and $v_2=(1,-1)/\sqrt2$. Their dot product is zero. Reversing either direction changes the sign of its scores and leaves the reconstructed points unchanged. Tied eigenvalues can allow different valid rotations within the tied space.

### Projection, variance and reconstruction

The explained variance ratio of component $i$ is $\lambda_i/\sum_j\lambda_j$. The first ratio here is $24/(24+8/3)=72/80=0.9$. The second accounts for 10%. For a 95% threshold we need both.

The projection and its approximate inverse are

```math
Z=X_cW_k,\qquad \hat X=ZW_k^T+\mu.
```

For the first observation, multiply each centered coordinate by the corresponding component entry, then add.

```math
\begin{aligned}
z_1&=(-4)/\sqrt2+(-2)/\sqrt2=-6/\sqrt2\approx-4.242641\\
\hat x_1&=(10,10)+(-6/\sqrt2)(1,1)/\sqrt2\\
&=(10,10)+(-3,-3)=(7,7)\\
x_1-\hat x_1&=(6,8)-(7,7)=(-1,1)
\end{aligned}
```

The residual is perpendicular to the retained axis. The second observation projects to the same score. The missing coordinate is proportional to A minus B, precisely the sign needed by the routing team. In the terminology of [Lesson 09](../09-information-theory/README.md), the balanced slower-server label has one bit of entropy. Each retained score still has one A and one B, so conditional entropy is also one bit. Mutual information with the retained score is **zero bits** in this exact four-row example.

Mean squared error (MSE) averages the squared residuals over all $nd$ entries. Each of the eight entries here has absolute error one. The result is $8/8=1$ square millisecond. Orthogonal directions add squared lengths independently. Dropping one component of sample variance $\lambda$ removes a sum of squares $(n-1)\lambda$.

```math
\mathrm{MSE}=\frac{1}{nd}\sum_{r=1}^{n}\sum_{j=1}^{d}(X_{rj}-\hat X_{rj})^2
=\frac{n-1}{nd}\sum_{i>k}\lambda_i
=\frac{3}{4\cdot2}\frac83=1
```

This identity applies on the fitted rows. The discarded sum alone measures lost sample variance. The factor in front converts it to per-entry reconstruction error. Maximizing retained variance therefore minimizes squared training reconstruction error among centered rank-$k$ orthogonal projections.

### Kernel PCA for nonlinear shapes

A straight line through the center of two concentric rings maps both rings to overlapping intervals. To capture radial structure, compare each pair of points with a radial basis function (RBF). $K$ is the matrix of pairwise similarities, $\gamma$ is a positive scale and $\lVert x_i-x_j\rVert$ is Euclidean distance.

```math
K_{ij}=\exp(-\gamma\lVert x_i-x_j\rVert^2)
```

At $\gamma=0.5$, distance zero gives 1. Distance two gives $\exp(-0.5\times4)=0.135335$. Larger gamma makes the similarity fall off sooner. The kernel acts like a dot product in a different feature space. No explicit coordinates in that space are needed.

1. Center the kernel by subtracting the row mean and column mean from each entry and adding the grand mean once.
2. Find the eigenvectors $v$ and positive eigenvalues $\lambda$ of this centered matrix $K_c$.
3. Normalized direction coefficients are $v/\sqrt{\lambda}$. The **training scores** are $K_c v/\sqrt{\lambda}=\sqrt{\lambda}v$. Using the coefficients as coordinates gives the wrong scale.

Other choices include a polynomial kernel $(x\cdot y+c)^m$ with nonnegative offset $c$ and positive integer degree $m$. A sigmoid similarity requires care because it can produce an indefinite matrix. The lab implements the RBF path only.

![A line overlaps both rings while the first RBF score at gamma 0.5 separates their ranges](outputs/rings.png)

There are twelve equally spaced points per ring. Several points land on top of each other. Compare the smaller score of either group with the largest score of the other. The larger of the two directed differences must be positive for a clean threshold. The measured margin is +0.731507 at gamma 0.5. At 0.1, 1 and 5 the leading coordinate does not separate these groups. The result depends on the kernel and sample.

### t-SNE and the previous lesson's KL divergence

t-distributed Stochastic Neighbor Embedding gives close pairs more weight. Let $d_{ij}$ be the original distance from point $i$ to another point $j$. The conditional neighbor probability is

```math
p_{j\mid i}=\frac{\exp(-d_{ij}^2/(2\sigma_i^2))}
{\sum_{r\ne i}\exp(-d_{ir}^2/(2\sigma_i^2))}.
```

The bandwidth $\sigma_i$ controls the spread around point $i$. Distances 1, 2, 3 at bandwidth 1 give unnormalized weights 0.606531, 0.135335 and 0.011109. Divide by 0.752975 to obtain 0.8055, 0.1797 and 0.0148. The effective neighbor count is $\exp(H(P_i))=1.7244$ with entropy in nats. This is **perplexity**. The same exponential as in language modeling is applied here to a distribution over neighbors. Full t-SNE adjusts each bandwidth to approach the requested perplexity. Perplexity is a soft count smaller than the number of observations.

Symmetrize directed probabilities as $p_{ij}=(p_{j\mid i}+p_{i\mid j})/(2n)$. Now let $y_i$ be the map coordinate. The low-dimensional Student distribution gives a pair weight $w_{ij}=1/(1+\lVert y_i-y_j\rVert^2)$ and $q_{ij}=w_{ij}/\sum_{r\ne s}w_{rs}$. Self-pairs have zero weight. The heavier tail leaves room to spread points apart. The optimizer moves the map coordinates to reduce

```math
D_{\mathrm{KL}}(P\|Q)=\sum_{i\ne j}p_{ij}\ln\frac{p_{ij}}{q_{ij}}.
```

A genuine neighbor with large $p_{ij}$ and tiny $q_{ij}$ is expensive. In the four-point demonstration, two close pairs are separated by five units. Keeping both pairs costs 0.140524 nats. Swapping the positions of the two middle observations breaks the pairs and raises the cost to 2.705432. The demonstration evaluates two layouts using a common bandwidth. The actual digit maps use the full scikit-learn optimizer.

### UMAP and a weighted neighbor graph

Uniform Manifold Approximation and Projection starts with a graph. A point is a node, a neighborhood relation is an edge and the edge weight measures local connection strength. Let $\rho_i$ be a local distance offset, usually based on the nearest nonzero distance, and let $\sigma_i$ be a positive local scale. A directed weight for a selected neighbor and the default fuzzy union of opposite edges are

```math
a_{ij}=\exp\left(-\frac{\max(0,d_{ij}-\rho_i)}{\sigma_i}\right),
\qquad w_{ij}=a_{ij}+a_{ji}-a_{ij}a_{ji}.
```

For distance 2, offsets of 1 and scales 1 and 2, the directed strengths are $e^{-1}=0.367879$ and $e^{-1/2}=0.606531$. Their union is $0.367879+0.606531-0.223130=0.751280$. These weights express local membership. They need not sum to one.

UMAP then fits a low-dimensional graph using attractive updates for connected points and sampled repulsive updates. The objective is motivated by fuzzy-set cross-entropy. Increasing `n_neighbors` broadens the scale used to build the graph. Increasing `min_dist` encourages less tightly packed layouts. It does not impose a hard lower bound on every pairwise distance.

## 5. Visualization

### Reconstructing the same digits

![Six observed digits and reconstructions from 10, 50 and 200 scores](outputs/reconstruction.png)

The loop and diagonal of the first digit become clearer as more directions return. The reconstruction is an estimate formed from the global mean and the retained axes. The measurement uses the raw reconstruction. Clipping to [0, 1] is for display only.

### Choosing a dimension

![Cumulative variance for the digits, redundant features and independent noise](outputs/variance.png)

On the left, the first 250 components of the digit data show diminishing gains. On the right, five informative columns and 45 linear combinations have rank at most five. With 45 independent noise columns, the first five components retain only 22.5719% and reaching 95% takes 46. An elbow measures diminishing variance gains. A prediction task can depend on a low-variance direction.

### Comparing two-dimensional maps

![PCA, t-SNE and UMAP on the same 5,000 digits](outputs/methods.png)

Every point is an image. Colors are labels added after fitting. For image $i$, let $A_i$ contain its ten closest other images in 784 dimensions and $B_i$ its ten closest in the map. The lab uses Euclidean distance and averages $|A_i\cap B_i|/10$ over 5,000 images. A point sharing four of its ten original neighbors scores 0.4. Same-digit agreement instead counts neighbors with a matching label, including newly introduced neighbors.

The t-SNE map at perplexity 30 retains 45.46% of exact neighbors. Yet 91.41% of map neighbors have the same digit label. The gap explains why tidy-looking groups can conceal changes in local relationships. Neither number is a classifier test accuracy.

![Three t-SNE maps with perplexities 5, 30 and 100](outputs/perplexity.png)

Perplexity 5 produces many small pockets here. At 30 several groups become easier to distinguish. At 100 broader groups appear, with more overlap among some digits. Rankings can change with a different sample or metric. Empty space between groups is unreliable evidence about original distances.

![UMAP maps varying graph size and minimum distance separately](outputs/umap.png)

Compare the first and second panels for the effect of `min_dist`. The same neighbor count produces a more spread-out map at 0.8. Compare the first and last for a larger graph neighborhood at fixed minimum distance. All plots use one seed, so the experiment measures parameter sensitivity under a fixed initialization policy. Absolute map orientation and cluster area have no direct physical meaning.

## 6. Build from scratch

Run [main.py](main.py) first. The standard-library path uses [pca.py](pca.py) to implement column means, covariance, symmetric eigendecomposition, projection, reconstruction, an RBF kernel and MSE. [neighborhoods.py](neighborhoods.py) exposes the calculations behind a t-SNE neighborhood, two candidate layout costs and one UMAP edge. The large-scale neighborhood search and layout optimizers are delegated to their libraries.

```python
from pca import PCA, mse

rows = ((6, 8), (8, 6), (12, 14), (14, 12))
model = PCA.fit(rows)
scores = model.transform(rows, k=1)
restored = model.inverse_transform(scores)
print(model.explained(1))
print(mse(rows, restored))
```

## 7. Code explanation

1. `PCA.fit` is a class method that returns an immutable fitted model. A Java static factory returning a record is a close analogy. A record containing arrays still needs defensive copies. This model stores nested tuples.
2. `zip(*rows, strict=True)` reads down the columns. The star expands the table into row arguments. For the first feature it yields `(6, 8, 12, 14)`. Checking widths prevents silent truncation.
3. `eigenpairs` starts with the identity axes. Each Jacobi rotation chooses two columns, rotates them to remove their mutual covariance and updates the corresponding basis vectors. For a two-by-two block with diagonal entries $a,d$ and cross term $b$, the new cross term is $b\cos(2\theta)+(d-a)\sin(2\theta)/2$. Choosing $\theta=\operatorname{atan2}(2b,a-d)/2$ makes it zero. Here $a=d$ and $b>0$, giving 45 degrees. Additional sweeps handle larger matrices. Sorting diagonal values and axes together keeps scores aligned.
4. `transform` centers a new row with the saved mean and takes one dot product per retained direction. `inverse_transform` reads the score width, forms that many weighted directions and adds the mean. A reduced vector can never recover arbitrary discarded coordinates.
5. `explained` uses the full variance sum in its denominator. Using only selected eigenvalues would misleadingly yield 100% at every choice of $k$. A constant dataset has zero total variance. This lab rejects it because the ratio is undefined.
6. `conditional` subtracts the smallest squared distance inside the exponent. The same factor cancels during normalization. This prevents an all-zero row for very distant neighbors.
7. `nearest` in [maps.py](maps.py) excludes self by row index, preserves distinct duplicate observations and uses stable index order for ties. Blocks limit the number of pairwise distances held at once.

Here $s$ denotes the number of Jacobi sweeps. Storage estimates exclude the supplied input.

| Operation | Time | Extra storage |
|---|---:|---:|
| Center and form covariance | O(nd²) | O(nd + d²) |
| Small cyclic eigensolver | O(sd³) | O(d²) |
| Project n rows | O(ndk) | O(nd + nk) in this implementation |
| Restore n rows | O(ndk) | O(nd + dk) |
| RBF training scores | O(n²d + sn³) | O(n²) |
| Exact pair costs for a fixed map | O(n²d) including input distances | O(n²) |
| Evaluation neighbors, block size b | O(n²d + n² log n) | O(bn + 10n) |

Exact t-SNE uses quadratic pair interactions. The experiment uses the Barnes-Hut approximation for the two-dimensional optimization, with roughly O(n log n) repulsive force work per iteration. Neighbor search and preprocessing cost additional time. UMAP usually uses a sparse graph and approximate search for larger inputs. Runtime depends on the metric, sample size, initialization and optimizer.

## 8. Execution

Run these commands from the learning project root in Windows PowerShell.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\10-dimensionality-reduction'
& $python -B -S "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
```

Observed output from the standard-library run follows.

```text
Paired service latencies in milliseconds
Mean: (10.0, 10.0)
Covariance row: (13.333333, 10.666667)
Covariance row: (10.666667, 13.333333)
Variances: (24.0, 2.666667)
First axis: (0.707107, 0.707107)
(6, 8) -> -4.242641 -> (7.0, 7.0)
(8, 6) -> -4.242641 -> (7.0, 7.0)
(12, 14) -> +4.242641 -> (13.0, 13.0)
(14, 12) -> +4.242641 -> (13.0, 13.0)
One axis: 90.00% variance, MSE = 1.000000
Components needed for 95%: 2
Two axes: MSE = 0.000000

Ring separation | positive gap means disjoint score ranges
  Linear  gap = -4.000000
 RBF 0.1  gap = -1.008629
 RBF 0.5  gap = +0.731507
 RBF 1.0  gap = -0.664283
 RBF 5.0  gap = -0.484379

Neighborhoods
sigma=0.5  probabilities=(0.9975, 0.0025, 0.0)  perplexity=1.0175
sigma=1.0  probabilities=(0.8055, 0.1797, 0.0148)  perplexity=1.7244
sigma=2.0  probabilities=(0.4866, 0.3344, 0.179)  perplexity=2.7864
Layout KL: intact=0.140524, swapped=2.705432
UMAP edge: forward=0.367879, reverse=0.606531, union=0.751280

Independent uniform coordinates | 200 distances to the cube center
d=   2  farthest/nearest=12.6485
d=  10  farthest/nearest=2.3638
d= 100  farthest/nearest=1.2636
d=1000  farthest/nearest=1.0820
```

All 46 [geometry and kernel](tests/test_pca.py) and [neighborhood](tests/test_neighborhoods.py) tests passed with and without site packages. Checks include eigenvector equations, orthogonality, repeated eigenvalues, training means on a new row, sample variance scaling, rank deficiency, invalid inputs, probability normalization, graph weights and checksum rejection.

## 9. Production approach

The optional CPU experiments need the packages in [requirements.txt](requirements.txt). Install them in the project environment if missing. The only data download is the public [MNIST archive distributed by Keras](https://keras.io/api/datasets/mnist/). [dataset.py](dataset.py) verifies the checksum from the [upstream loader](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) before saving or loading data. The ignored local `.cache` stores the archive, computed arrays and compiler caches. The main lab and unit tests work offline without this directory.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B -S "$lab\dataset.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\maps.py"
& $python -B "$lab\figures.py"
```

The [comparison](compare.py) checks small reconstructions against full scikit-learn PCA and RBF score products against KernelPCA. It checks the two-dimensional digit projection matrix against an independent solver and confirms the theoretical MSE for each component count. Comparing the projection matrix avoids arbitrary eigenvector sign changes. For the large example, NumPy computes the sample covariance and diagonalizes it.

```text
2D -> 1D | retained=0.900000  max reconstruction difference=1.78e-15
3D -> 2D | retained=0.999770  max reconstruction difference=6.77e-15
RBF kernel PCA agrees up to axis sign.
50 features with five informative columns
redundant=45  first five=100.0000%  k95=5
redundant= 0  first five=22.5719%  k95=46
MNIST | normalized pixels | first 5000 training images | k95=148
k=  2  retained=17.2721%  MSE=0.05554646
k= 10  retained=49.3472%  MSE=0.03401010
k= 50  retained=82.9134%  MSE=0.01147254
k=200  retained=96.8582%  MSE=0.00210954
Classifier | 3200 train, 800 validation, 1000 final test
k= 10  validation=82.000%
k= 30  validation=89.250%
k= 50  validation=90.250%
k=100  validation=90.125%
k=200  validation=90.250%
k=784  validation=89.375%
Selected k=50  refit on 4000  held-out accuracy=92.100%
```

The exploratory plots and reconstruction use all 5,000 rows. The classifier experiment starts independently from the original scaled rows. It uses a stratified 3,200 / 800 / 1,000 split within the first 5,000 training images. The separate official MNIST test partition is unused. Dividing by 255 is fixed in advance. PCA learns only from each training split.

The candidate counts are in increasing order. Ties keep the smaller count. Both 50 and 200 reached 90.25% validation accuracy. The difference between 50 and 100 was one validation example. The selected 50-component transform and logistic regression were fitted again on 4,000 development rows and scored once on the 1,000 reserved rows. Accuracy was 92.1% on this split. The results cannot establish a universal optimum.

The [map experiment](maps.py) uses the same 50-dimensional input for every nonlinear layout, with seed 42. The last three names encode neighbor count and ten times the minimum distance. A compatibility flag fixes the UMAP layout pipeline used in the initial run. All three layouts were reproduced with identical coordinates. The [figure generator](figures.py) reads cached arrays without training a second model.

```text
MNIST | 5000 rows | recall@10 against 784 pixels
PCA50         recall=0.8136  same digit=0.8975
PCA2          recall=0.0440  same digit=0.3942
tsne5         recall=0.4260  same digit=0.9121
tsne30        recall=0.4546  same digit=0.9141
tsne100       recall=0.4172  same digit=0.9005
umap15_1      recall=0.3261  same digit=0.9061
umap15_8      recall=0.2184  same digit=0.8310
umap50_1      recall=0.2791  same digit=0.8611
```

### Reference details

The [course page](https://aiengineeringfromscratch.com/learn/math-foundations/dimensionality-reduction) and [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/10-dimensionality-reduction/docs/en.md) show direct mapping of 784 pixels. The [reference Python program](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/10-dimensionality-reduction/code/dim_reduction.py) applies 50-component PCA first and already has an inverse transform. We follow that preprocessing order. Pixel normalization changes MSE by a factor of $1/255^2$ relative to raw intensities when the reconstruction is scaled consistently. The local lab uses the Keras archive in place of the reference OpenML fetch.

The [scikit-learn PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) explains the sample divisor. The [t-SNE documentation](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html) uses `max_iter` in the installed API. See [UMAP parameters](https://umap-learn.readthedocs.io/en/latest/parameters.html), [UMAP graph construction](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html) and [interpreting t-SNE plots](https://distill.pub/2016/misread-tsne/) for the limitations of two-dimensional maps.

## 10. Real-world applications

- **Java inference.** Persist the feature order, units, training means, optional scales, projection matrix and classifier version together. In Java, subtract the training mean and accumulate a dot product per axis. Check cross-language results on known rows before rollout. Scikit-learn PCA supports new rows directly. UMAP supports approximate transformation. The scikit-learn t-SNE implementation fits a layout for the supplied set.
- **Embedding search.** Compare recall at the intended retrieval depth, query latency, storage and the same similarity metric used in the index. A projection that reconstructs vectors well may still change their nearest neighbors.
- **Monitoring.** Residuals can expose departures from a learned subspace. Use held-out normal traffic to set an alert threshold. A large change along a retained direction can still have a small residual.
- **Storage.** Fifty coefficients per image require about 6.38% as many scalar entries as 784 pixels. Byte savings also depend on precision, metadata and sharing the learned matrix across images.

All experiments ran on CPU. The nonlinear maps use one random seed. No Java deployment, GPU benchmark or production traffic study was performed.

[Previous · Information Theory — Entropy and KL Divergence](../09-information-theory/README.md) · [Next · Singular Value Decomposition](../11-singular-value-decomposition/README.md)
