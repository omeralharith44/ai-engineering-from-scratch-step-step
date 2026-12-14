# 03 · Matrix Transformations & Eigenvalues

[Phase 01](../../ROADMAP.md#phase-01) · [Application](main.py) · [Geometry](transforms.py) · [Eigensolver](spectrum.py) · [NumPy checks](compare.py)

## 1. The problem

A training pipeline rotates an image and then stretches it. A separate routine updates the annotated corner by stretching first and rotating second. Both results pass the area check. The corner label has moved away from its target.

This lab tracks the point (2, 1) through both pipelines. A second experiment asks which input lines survive a transformation, then uses those lines to predict three passes without multiplying the matrix three times.

## 2. The concept

Use column vectors, the center of the transformation as the origin, positive x to the right and positive y upward. Each operation below is linear. It preserves addition and scalar multiplication, so it fixes the origin. Moving the origin requires a separate translation.

Let `e₁ = (1, 0)` and `e₂ = (0, 1)` be unit steps. For an arbitrary matrix M the product with the first step selects the first column. The second step selects the second column.

```math
M=\begin{bmatrix}a&b\\c&d\end{bmatrix},
\quad M e_1=\begin{bmatrix}a\\c\end{bmatrix},
\quad M e_2=\begin{bmatrix}b\\d\end{bmatrix}
```

Every point (x, y) is x copies of the first step plus y copies of the second. Distributing the transformation gives `M(x, y) = x M e₁ + y M e₂`. The unit square therefore lands at the origin, the first column, the sum of the columns and the second column, in that order. If the columns become dependent, the square can collapse.

## 3. Under the hood

Consider a rectangle with corners (0, 0), (2, 0), (2, 1) and (0, 1). Track its opposite corner p = (2, 1). Let R denote a counterclockwise quarter turn and S a horizontal stretch by 2 plus a vertical shrink by 0.5.

| Pipeline | First step | Second step | Final area |
|---|---|---|---:|
| Rotate, then scale | R(2, 1) = (-1, 2) | S(-1, 2) = (-2, 1) | 2 |
| Scale, then rotate | S(2, 1) = (4, 0.5) | R(4, 0.5) = (-0.5, 4) | 2 |

The distance between the two reported corners is `√((−2 + 0.5)² + (1 − 4)²) = √(2.25 + 9) = √11.25 ≈ 3.354` coordinate units. A position check catches the mismatch that an area check misses.

In [Lesson 02](../02-vectors-matrices-operations/README.md) each example was a row. For a matrix of row examples X the equivalent transformation is `X @ M.T`. The present lab uses a single column p and computes `M @ p` through a function named `apply`.

## 4. Mathematics

### Rotation, scaling, shear and reflection

For a unit arrow at angle θ from positive x, cosine gives the horizontal coordinate and sine gives the vertical coordinate. Rotating the first unit step gives (cos θ, sin θ). The second step must stay a quarter turn ahead. Its coordinates become (−sin θ, cos θ). Place those two arrows in the columns.

```math
R(\theta)=
\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}
```

At 90 degrees the first step points straight up, so cosine is 0 and sine is 1. At 45 degrees the two coordinates are equal. Calling either coordinate t, the unit length gives `t² + t² = 1`, then `2t² = 1`, then `t = √(1/2) ≈ 0.70711` in the first quadrant. Python's trigonometric functions use radians. Multiplying degrees by π/180 converts 90 degrees to π/2 radians.

For the specific maps below, every row shows one operation on the same point. Matrix entries are listed by row.

| Map | Rows | Coordinate rule | Image of (2, 1) | Determinant |
|---|---|---|---|---:|
| Quarter turn R | (0, -1), (1, 0) | (−y, x) | (0 − 1, 2 + 0) = (−1, 2) | 1 |
| Scale S | (2, 0), (0, 0.5) | (2x, 0.5y) | (2 × 2, 0.5 × 1) = (4, 0.5) | 1 |
| Horizontal shear H | (1, 1), (0, 1) | (x + y, y) | (2 + 1, 1) = (3, 1) | 1 |
| Mirror across y | (−1, 0), (0, 1) | (−x, y) | (−2, 1) | −1 |

A pure horizontal shear adds k times y to x. It leaves the x-axis fixed because y is zero there. A vertical shear adds k times x to y. Each has determinant one. Putting both coefficients in opposite corners of the same matrix gives determinant `1 − kₓkᵧ`. To chain two pure shears, multiply their matrices.

For a square matrix the absolute determinant measures area scaling in 2D and volume scaling in 3D. A negative determinant reverses orientation. Zero means a dimension has collapsed. A rotation also preserves every length and angle. A shear can change both while preserving area.

### Composition

For column vectors, the matrix closest to the point acts first. The expression `S(Rp)` becomes `(SR)p`. Work out each row-column product.

```text
SR = ((2 × 0 + 0 × 1,     2 × (-1) + 0 × 0),
      (0 × 0 + 0.5 × 1,   0 × (-1) + 0.5 × 0))
   = ((0, -2), (0.5, 0))

RS = ((0 × 2 - 1 × 0,     0 × 0 - 1 × 0.5),
      (1 × 2 + 0 × 0,     1 × 0 + 0 × 0.5))
   = ((0, -0.5), (2, 0))
```

These products differ. Uniform scaling would commute with a rotation because it multiplies every coordinate by the same scalar. For either order, area factors multiply. Here `det(SR) = 0 × 0 − (−2) × 0.5 = 1` and `det(RS) = 0 × 0 − (−0.5) × 2 = 1`.

The extended run rotates eight unit-circle points by 30 degrees, scales by (1.5, 0.8), then applies a horizontal shear of 0.3. The area factor is `1 × (1.5 × 0.8) × 1 = 1.2`. The first point starts at (1, 0), rotates to approximately (0.866025, 0.5), scales to (1.299038, 0.4), then moves to (1.299038 + 0.3 × 0.4, 0.4) ≈ (1.41904, 0.4).

### A fixed axis in 3D

With right-handed coordinates a positive quarter turn keeps the named axis and rotates the other two. The signs follow the cyclic order x → y → z → x. Set c = cos θ and s = sin θ.

```math
R_x=\begin{bmatrix}1&0&0\\0&c&-s\\0&s&c\end{bmatrix},
\quad R_y=\begin{bmatrix}c&0&s\\0&1&0\\-s&0&c\end{bmatrix},
\quad R_z=\begin{bmatrix}c&-s&0\\s&c&0\\0&0&1\end{bmatrix}
```

At 90 degrees, c = 0 and s = 1. Applying the three rotations separately to (2, 1, 3) gives (2, −3, 1), (3, 1, −2) and (−1, 2, 3). For example, around z the new x is `0 × 2 − 1 × 1 = −1`, the new y is `1 × 2 + 0 × 1 = 2` and z stays 3. All three determinants equal 1. The same point reflected across the xy-plane becomes (2, 1, −3). Shearing x by twice z gives (8, 1, 3).

### The lines that survive

Consider the matrix A below. The point (2, 1) moves to (5, 4). Its slope changes from 1/2 to 4/5. Two diagonal lines behave differently.

```math
A=\begin{bmatrix}2&1\\1&2\end{bmatrix},
\qquad Av=\lambda v,\qquad v\ne 0
```

An **eigenvector** v is a nonzero vector for which this equation holds. The **eigenvalue** λ is its scalar factor. A positive value keeps the arrow pointing the same way. A negative value reverses it. A zero value sends the arrow to the origin. The zero input is excluded because it would satisfy the equation for every λ.

```text
A(1, 1)  = (2 × 1 + 1 × 1,    1 × 1 + 2 × 1)    = (3, 3)  = 3(1, 1)
A(1, -1) = (2 × 1 + 1 × (-1), 1 × 1 + 2 × (-1)) = (1, -1) = 1(1, -1)
```

A nonzero multiple of an eigenvector gives another eigenvector on the same line. To compare answers, check the equation. Two implementations may legitimately choose opposite signs.

### Finding eigenvalues without guessing

The identity I leaves v unchanged, so λv equals λIv. Move both terms to the left and factor out v.

```math
Av=\lambda Iv
\quad\Rightarrow\quad (A-\lambda I)v=0
\quad\Rightarrow\quad \det(A-\lambda I)=0
```

If the matrix in parentheses had an inverse, multiplying by it would force v to be zero. A nonzero solution requires this matrix to collapse a direction. That is why the determinant must vanish.

For rows (a, b) and (c, d), subtract λ only on the diagonal. Expand the determinant to obtain the **characteristic equation**.

```text
(a − λ)(d − λ) − bc = 0
ad − aλ − dλ + λ² − bc = 0
λ² − (a + d)λ + (ad − bc) = 0
```

The trace T is the sum of the diagonal, a + d. Write δ for the determinant ad − bc. Completing the square gives a formula for both roots.

```text
λ² − Tλ = −δ
λ² − Tλ + T²/4 = T²/4 − δ
(λ − T/2)² = (T² − 4δ)/4
λ = (T ± √(T² − 4δ))/2
```

The symbol ± gives one root with addition and one with subtraction. The number under the square root is the discriminant. For A the trace is 2 + 2 = 4 and the determinant is 2 × 2 − 1 × 1 = 3.

```text
Discriminant = 4² − 4 × 3 = 16 − 12 = 4
λ₁ = (4 + √4)/2 = (4 + 2)/2 = 6/2 = 3
λ₂ = (4 − √4)/2 = (4 − 2)/2 = 2/2 = 1
```

For λ = 3, the first row of A − 3I gives −x + y = 0. Choose x = 1, then y = 1. For λ = 1, the first row of A − I gives x + y = 0. Choose x = 1, then y = −1. Both arrows have length √2. Dividing by √2 gives the unit vectors printed by the program.

As a second check, rows (4, 2) and (1, 3) give T = 4 + 3 = 7, δ = 4 × 3 − 2 × 1 = 10 and discriminant 49 − 40 = 9. The roots are (7 + 3)/2 = 5 and (7 − 3)/2 = 2. Their sum is 7 and their product is 10.

### Eigendecomposition and repeated application

Put two independent eigenvectors into the columns of V. Put their eigenvalues, in the same order, on the diagonal of D. The column equations combine into AV = VD. Multiplying on the right by the inverse gives A = VDV⁻¹.

```math
V=\begin{bmatrix}1&1\\1&-1\end{bmatrix},
\quad D=\begin{bmatrix}3&0\\0&1\end{bmatrix},
\quad V^{-1}=\tfrac12\begin{bmatrix}1&1\\1&-1\end{bmatrix}
```

Read this product from right to left. The inverse changes to eigenvector coordinates. D scales the two coordinates independently. V returns to the original axes. A general change of basis can also involve nonperpendicular axes.

For p = (2, 1) the new coordinates are ((2 + 1)/2, (2 − 1)/2) = (1.5, 0.5). After three passes the factors are 3 × 3 × 3 = 27 and 1 × 1 × 1 = 1. The coordinates become (40.5, 0.5). Returning to the original axes gives (40.5 + 0.5, 40.5 − 0.5) = (41, 40). Direct multiplication confirms (2, 1) → (5, 4) → (14, 13) → (41, 40).

**The previous weights.** Use only the linear part of Lesson 02, W with rows (1, 1) and (2, −1). Its trace is 0 and its determinant is −3, so λ² − 3 = 0. The roots are √3 and −√3. Squaring both gives 3. Indeed, W² has rows (1 + 2, 1 − 1) and (2 − 2, 2 + 1), which gives 3I. Two passes send (3, 4) to (7, 2) and then to (9, 12). This argument excludes the bias and ReLU.

### When a real eigenbasis fails

- A quarter turn gives λ² + 1 = 0. Its roots are i and −i, where i² = −1. Python writes them as `1j` and `-1j`. No nonzero real arrow stays on its line. A complex pair alone does not establish a distance-preserving rotation.
- A pure horizontal shear has the root 1 twice. Only vectors on the horizontal axis stay on their line. Two independent columns for V are unavailable. In contrast, for the identity every direction works.
- A zero eigenvalue makes A singular. Diagonalization only requires V to be invertible. The matrix with rows (1, 2) and (2, 4) has roots 5 and 0 and still has two independent eigenvectors.

## 5. Visualization

![Two rectangles of area two with different transformed corners](outputs/order.svg)

The orange marker tracks the same corner in each panel. Both pipelines keep the origin fixed. The narrower rectangle is taller because the long side was stretched before the turn. The marker is a direct check on the order of operations.

## 6. Build from scratch

[transforms.py](transforms.py) uses small immutable tuples. Matrix multiplication applies the left matrix to each column of the right matrix. The public composition function accepts steps in the order they occur.

```python
result = first
for step in steps:
    result = multiply(step, result)
return result
```

[spectrum.py](spectrum.py) solves the characteristic equation using only the standard library. For a real root, take a nonzero row (x, y) from A − λI. The vector (y, −x) is perpendicular to that row because xy − yx = 0. The other row depends on the first. Normalizing gives a unit eigenvector. When both rows vanish, the coordinate axes form a valid basis.

## 7. Code explanation

- `compose(TURN, RESIZE)` reads like a Java pipeline. Its matrix is `RESIZE @ TURN` under the column convention. Python tuples provide storage. The functions implement the arithmetic explicitly.
- `rotation(90, axis="z")` takes degrees and a keyword-only axis. Exact quarter turns avoid a tiny sine error at 180 degrees that could change the root classification.
- For distinct real roots, the implementation first computes the larger-magnitude root without subtracting nearly equal numbers. Dividing the determinant by that root yields the other one. It also rescales very large or tiny matrices before forming squared terms. Finite precision can still obscure near-repeated roots.
- `real_pairs` counts independent directions separately from root multiplicity. `diagonalize` rejects an incomplete basis or nearly parallel unit columns. The residual length ‖Av − λv‖ checks the equation for each computed pair.
- The 2 × 2 formulas use constant time and space. For dimension d, applying a dense map takes O(d²) time and O(d) output space. Combining two maps by the direct algorithm takes O(d³) time and O(d²) space. Applying a precomposed map to N points takes O(Nd²) time.

## 8. Execution

Run from the project root in Windows PowerShell with the [project interpreter](../../README.md#quick-start). The extended run disables site packages and prints the square corners, the three rotated points and all eight circle samples.

```powershell
$lab = '.\01-math-foundations\03-matrix-transformations'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --geometry
& $python -B -m unittest discover -s $lab -v
```

Default output from the local run

```text
Keypoint (2, 1) | centered coordinates
Rotate then scale -> (-2, 1) | det=1
Scale then rotate -> (-0.5, 4) | det=1
Mixing matrix | rows (2, 1), (1, 2)
(2, 1) -> (5, 4)
(1, 1) -> (3, 3)
(1, -1) -> (1, -1)
lambda=3 | unit=(0.70711, 0.70711) | residual=0.00e+00
lambda=1 | unit=(0.70711, -0.70711) | residual=0.00e+00
Rebuilt rows = (2, 1), (1, 2)
After 3 passes | (2, 1) -> (41, 40)
Extra example | eigenvalues=(5.0, 2.0)
Quarter turn | eigenvalues=(1j, -1j) | real directions=0
Lesson 02 weights only | (3, 4) -> (7, 2) -> (9, 12)
Weight eigenvalues = 1.73205, -1.73205
```

All 29 [geometry](tests/test_transforms.py) and [eigenvalue](tests/test_spectrum.py) tests passed with NumPy present. The checks include all six pairwise distances between square corners, both operation orders, repeated roots, collapse, complex roots and reconstruction.

## 9. Production approach

[compare.py](compare.py) uses the [optional NumPy dependency](requirements.txt). Run it with the project interpreter.

```powershell
& $python -B "$lab\compare.py"
```

```text
NumPy 2.5.5 | three rotation axes, eight points and 10 spectra passed
Symmetric example as covariance | largest variance share = 75%
```

Use [NumPy eig](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html) for a general square array and [eigh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html) for a real symmetric array. The latter returns eigenvalues in ascending order. Keep columns paired with the corresponding eigenvalues. Compare residuals, reconstructions and subspaces when ordering or signs differ. The short quadratic solver only handles real 2 × 2 inputs and returns directions only for real roots.

## 10. Real-world applications

- **Image augmentation.** Share the same forward map and center between an image and its landmarks. Pixel coordinates often increase downward. Convert the coordinate convention explicitly. Image resampling can use an inverse map from output pixels back to source pixels. This lab traces coordinates only.
- **PCA.** If A represents a covariance matrix, its largest eigenvalue accounts for 3/(3 + 1) = 3/4 = 75% of total variance. The corresponding direction is the line through (1, 1). [Dimensionality reduction](../../ROADMAP.md#phase-01) follows in Lesson 10.
- **Repeated linear updates.** A component on an eigenline scales by λ at every step. Its magnitude grows for |λ| > 1 and decays for |λ| < 1. A shear sends (0, 1) to (5, 1) after five passes despite both roots being 1. Nonlinear recurrent models need a more detailed analysis.
- **Spectral clustering.** Eigenvectors of a graph Laplacian can encode structure among connected examples. The [spectral clustering documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html) describes the normalized Laplacian used in that method.

[Explanation guide](outputs/prompt-transformation-visualizer.md) · [Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/matrix-transformations) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/03-matrix-transformations/code/transformations.py)

[Previous · Vectors, Matrices & Operations](../02-vectors-matrices-operations/README.md) · [Next · Calculus for ML — Derivatives & Gradients](../04-calculus-for-ml/README.md)
