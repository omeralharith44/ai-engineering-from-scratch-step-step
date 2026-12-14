# 02 · Vectors, Matrices & Operations

[Phase 01](../../ROADMAP.md#phase-01) · [Application](main.py) · [Vector and Matrix classes](algebra.py) · [Library comparisons](compare.py) · [Area diagram](outputs/area.svg)

## 1. The problem

A Java service batches two monitoring windows. The Python service returns two numbers per window. When window B is scored alone the result is (2, 8). A batched implementation gives it (4, 8). Both the expected and observed batches have shape (2, 2). Window A even passes a spot check.

A bias was attached to the position of a request in the batch. It belongs to the position of an output within each request. We will trace the first incorrect number and turn this distinction into a software test.

## 2. The concept

[Lesson 01](../01-linear-algebra-intuition/README.md) represented an incident as a vector. Keep the coordinate order (retries, timeouts). Here we use two synthetic windows and a different second weight row to make the effect of transposition visible.

| Window | Retries | Timeouts |
|---|---:|---:|
| A | 3 | 4 |
| B | 6 | 1 |

A vector is an ordered sequence of coordinates. An explicit column stores two coordinates in shape (2, 1). A row stores them in shape (1, 2). A matrix can store several examples or define a transformation. The meaning of each axis determines which operation is appropriate.

The layer produces two illustrative signals. The first measures the excess of the sum of both counters above five. The second measures the excess of twice the retries over the timeouts and a further allowance of three. Each signal has a floor at zero. The coefficients are fixed for teaching, and neither signal is a probability.

- A **weight** multiplies one input. Each weight row defines one output.
- A **bias** shifts a weighted sum by a constant. A negative offset can act as a threshold before clipping.
- **ReLU**, the rectified linear unit, keeps positive values and replaces negative ones with zero. At zero its output is zero.
- A **forward pass** evaluates the calculation with the current parameters. No learning takes place in this lab.

## 3. Under the hood

First follow A as a column. A weight matrix acts on the two unit steps along the input axes. One extra retry moves the raw output by (1, 2). One extra timeout moves it by (1, -1). Those two vectors are the columns of the weight matrix. Adding three copies of the first and four of the second gives (3, 6) + (4, -4) = (7, 2).

```mermaid
flowchart LR
    A["A = (3, 4)"] --> B["Weighted sums (7, 2)"]
    B --> C["Offsets (-5, -3)"]
    C --> D["Before activation (2, -1)"]
    D --> E["ReLU (2, 0)"]
```

For a batch, put each window in its own row. Keep weight rows in output order. Transpose the weights to use each output's weights as a column. Add the same row of offsets to every window. Compare each resulting row with the corresponding single-window computation.

## 4. Mathematics

### Shapes determine which coordinates meet

Let `X` contain the input rows, `W` the weight rows, and `b` the bias row. The superscript `T` means transpose, which exchanges row and column indices.

```math
X=\begin{bmatrix}3&4\\6&1\end{bmatrix},\quad
W=\begin{bmatrix}1&1\\2&-1\end{bmatrix},\quad
W^T=\begin{bmatrix}1&2\\1&-1\end{bmatrix},\quad
b=\begin{bmatrix}-5&-3\end{bmatrix}
```

For a single column `x`, the equation is `ReLU(Wx + bᵀ)`. In row form, each row of `W` must become a column so it can meet the input row. This gives `ReLU(XWᵀ + b)` with row broadcasting.

With `m` windows, `n` features and `p` outputs, the shapes are

```text
X         W.T       raw          bias        shifted
(m, n) @ (n, p) -> (m, p)   +   (1, p)  ->  (m, p)
```

Each row needs exactly one weight for every feature, which explains why the inner sizes must match. The two remaining axes identify the window and the output. With three windows, two features and four outputs, (3, 2) @ (2, 4) produces (3, 4). The product (3, 2) @ (4, 2) fails because a pair of coordinates cannot match four weights.

### Matching positions and weighted sums

For same-shaped matrices, addition, subtraction and element-wise multiplication combine matching positions. A scalar multiplies every entry. For the first row of our example these operations give

```text
X + W.T     (3 + 1, 4 + 2) = (4, 6)
X - W.T     (3 - 1, 4 - 2) = (2, 2)
2 * X       (2 × 3, 2 × 4) = (6, 8)
```

The element-wise product, also called a Hadamard product, keeps one answer per position. It can apply a mask or scale selected values.

```text
X * W.T   row A   (3 × 1, 4 × 2)    = (3, 8)
          row B   (6 × 1, 1 × (-1)) = (6, -1)
```

Matrix multiplication takes every left row against every right column. Let `S` denote the raw scores. Subscripts `i` and `j` identify a window and an output. The index `k` runs across the `n` features. The sum symbol adds all the paired products.

```math
S_{ij}=\sum_{k=1}^{n} X_{ik}(W^T)_{kj}=\sum_{k=1}^{n} X_{ik}W_{jk}
```

```text
A, output 1    3 × 1 + 4 × 1    = 3 + 4  = 7
A, output 2    3 × 2 + 4 × (-1) = 6 - 4  = 2
B, output 1    6 × 1 + 1 × 1    = 6 + 1  = 7
B, output 2    6 × 2 + 1 × (-1) = 12 - 1 = 11
```

Both products have four cells here. Only the matrix product combines both features for each signal. Even a missing transpose can escape a shape check. The first entry of `X @ W` would be `3 × 1 + 4 × 2 = 3 + 8 = 11`, where the intended answer is 7.

### Bias, broadcasting and activation

**Broadcasting** reuses an operand along compatible axes. [NumPy's rules](https://numpy.org/doc/stable/user/basics.broadcasting.html) compare axes from the right. Equal sizes match. A size of one can expand to the other size. Missing leading axes act like ones. Other pairs fail. The local class uses explicit two-dimensional shapes. Its loop reads index zero on each axis of size one.

Write `Z` for the shifted values and `Y` for the final outputs. The bias index `j` names the output and stays independent of the window index `i`. The function `max` selects the larger of its arguments.

```math
Z_{ij}=S_{ij}+b_j,\qquad Y_{ij}=\max(0,Z_{ij})
```

Correct row bias (1, 2) applied to (2, 2)

```text
A    (7 - 5,  2 - 3) = (2, -1) -> (2, 0)
B    (7 - 5, 11 - 3) = (2,  8) -> (2, 8)
```

Accidental column bias (2, 1) applied to the same scores

```text
A    (7 - 5,  2 - 5) = (2, -3) -> (2, 0)
B    (7 - 3, 11 - 3) = (4,  8) -> (4, 8)
```

The first error occurs in A's second shifted value. ReLU hides it. B's first value stays positive and exposes the error. Reversing the rows makes the faulty output for B equal to (7 - 5, 11 - 5) = (2, 6). Scoring a single row with the same mistake produces an unexpected (2, 2) array. With three windows the two leading sizes are 3 and 2, so broadcasting fails.

### Identity, determinant and inverse

First consider the part of the computation before adding the bias. The **identity** matrix preserves both input axes. Its diagonal contains ones and its other entries are zero. For our input, multiplying by the identity gives (1 × 3 + 0 × 4, 0 × 3 + 1 × 4) = (3, 4).

A square matrix can stretch a unit square into a parallelogram. The **determinant** gives the signed area in two dimensions. Its absolute value is the area factor. A negative sign means the orientation reversed. A zero value means a dimension collapsed. In three dimensions the corresponding quantity is signed volume.

For a generic matrix with first row `(a, b)` and second row `(c, d)`, the two transformed edges are `u = (a, c)` and `v = (b, d)`. Here the four letters denote scalar entries. Rotate the first edge a quarter turn counterclockwise to get a perpendicular vector `(-c, a)` of the same length. Its dot product with the second edge gives the base length times the signed perpendicular height. This yields the area formula.

```text
det = (-c, a) · (b, d) = -cb + ad = ad - bc
det(W) = 1 × (-1) - 1 × 2 = -1 - 2 = -3
```

To undo the transform, find a matrix whose product with the original is the identity. Swap the two diagonal entries and negate the other two. Multiplication explains the construction.

```math
\begin{bmatrix}a&b\\c&d\end{bmatrix}
\begin{bmatrix}d&-b\\-c&a\end{bmatrix}
=\begin{bmatrix}ad-bc&-ab+ba\\cd-dc&-cb+da\end{bmatrix}
=(ad-bc)I
```

Divide the second matrix by the nonzero determinant to obtain the inverse. The superscript `−1` denotes the inverse transformation. A transpose alone generally cannot undo a transformation.

```math
W^{-1}=\frac{1}{-3}\begin{bmatrix}-1&-1\\-2&1\end{bmatrix}
=\frac{1}{3}\begin{bmatrix}1&1\\2&-1\end{bmatrix}
```

For A, undo the bias first, then apply the inverse to the raw column.

```text
(2, -1) - (-5, -3) = (2 + 5, -1 + 3) = (7, 2)
first input  = (1 × 7 + 1 × 2) / 3 = 9 / 3 = 3
second input = (2 × 7 - 1 × 2) / 3 = 12 / 3 = 4
```

This recovery uses the values before ReLU. The input (2, 5) gives (2 + 5, 4 - 5) = (7, -1), then (2, -4) after bias and (2, 0) after ReLU. Two different inputs now share the same output. An inverse of the weights cannot restore what the clipping discarded.

### From two to three dimensions

For a larger square matrix, remove row `i` and column `j` and take the determinant of what remains. Apply a checkerboard sign, positive in the top left, to get a **cofactor**. The **adjugate** is the transpose of the cofactor matrix. The inverse equals the adjugate divided by the nonzero determinant.

The comparison file uses rows (1, 2, 0), (0, 1, 1), (2, 0, 1). Expanding along the first row gives

```text
det = 1 × (1 × 1 - 1 × 0) - 2 × (0 × 1 - 1 × 2) + 0 × (0 × 0 - 1 × 2)
    = 1 × (1 - 0) - 2 × (0 - 2) + 0 × (0 - 2)
    = 1 + 4 + 0 = 5
```

## 5. Visualization

![The unit square, its image under W, and its image under a singular matrix](outputs/area.svg)

The solid and dashed edges start along the two coordinate axes. Under W they end at (1, 2) and (1, -1). Their far corner is (1 + 1, 2 - 1) = (2, 1). The last panel uses a different matrix S with both columns equal to (1, 0). It preserves only the sum of the coordinates. The distinct inputs (3, 4) and (6, 1) both become (7, 0).

## 6. Build from scratch

[algebra.py](algebra.py) builds a vector and a two-dimensional matrix from finite coordinates. The algorithm checks dimensions before doing arithmetic. It transposes the right operand once so that the inner loop can take a dot product of two ordinary rows.

```python
def __matmul__(self, other: Matrix) -> Matrix:
    if self.shape[1] != other.shape[0]:
        raise ValueError(f"Inner dimensions disagree for {self.shape} @ {other.shape}")
    columns = other.T.data
    return Matrix([_dot(row, col) for col in columns] for row in self.data)
```

[main.py](main.py) separates the general arithmetic from the layer's stricter contract. A bias must have one row with exactly one offset per output.

```python
expected = (1, weights.shape[0])
if bias.shape != expected:
    raise ValueError(f"Expected one bias row {expected}, got {bias.shape}")
return batch @ weights.T + bias
```

The layer then applies `.relu()` to the returned matrix. The demonstration of the invalid orientation deliberately bypasses this check.

## 7. Code explanation

| Python feature | Purpose in this lab |
|---|---|
| Frozen dataclass and tuple rows | Snapshot the values so later edits to the caller's nested lists cannot change the calculation. A Java record containing an array would still need a defensive copy. |
| `__mul__` and `__matmul__` | Python dispatches `*` and `@` to separate methods. Java code would typically use named methods such as `multiplyElements` and `matmul`. |
| `zip(*rows, strict=True)` | Unpack the rows and group entries at matching column indices. A ragged input is already rejected by the constructor. |
| `_elementwise` | Read the singleton index on each repeated axis and call the supplied operation. This avoids constructing two expanded inputs. |
| `Vector.column()` | Give one example an explicit column shape, allowing a direct check against the row-batch calculation. |
| `random.Random(seed)` | Use a private reproducible stream for a second demonstration without changing global random state. |

For an output of shape (m, p), element-wise arithmetic and ReLU take O(mp) time and output space. Transposing a matrix of size n × p takes O(np) time and space here. Matrix multiplication takes O(mnp) time, O(np) space for transposed columns and O(mp) space for the result. Recursive cofactor expansion grows factorially in the matrix size. It is practical here because the examples are tiny.

## 8. Execution

Run from the project root in Windows PowerShell after [initial setup](../../README.md#quick-start). The core program also runs with site packages disabled.

```powershell
$lab = '.\01-math-foundations\02-vectors-matrices-operations'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
```

The vertical bar separates matrix rows. The local run printed

```text
X * W.T = [3, 8 | 6, -1]
X @ W.T = [7, 2 | 7, 11]
Before ReLU = [2, -1 | 2, 8]
Correct bias (1, 2) -> [2, 0 | 2, 8]
Wrong bias (2, 1) -> [2, 0 | 4, 8]
Scored individually -> [2, 0 | 2, 8]
det(W) = -3 | W @ inverse = [1, 0 | 0, 1]
Recovered before ReLU = [3, 4 | 6, 1]
Seed 7 | (3, 1) -> (4, 1) -> (2, 1)
Hidden = [0 | 0 | 0 | 0] | untrained output = [0 | 0]
Seed 42 | (3, 1) -> (4, 1) -> (2, 1)
Hidden = [0 | 2.70483 | 0 | 0] | untrained output = [-1.62918 | 0.482896]
```

The second demonstration uses the redundant third feature from Lesson 01 and the input (3, 4, 7). The first weights have shape (4, 3), the second (2, 4). Only the hidden layer applies ReLU. Seed 7 leaves no positive hidden value. With zero output biases, all weighted sums are then zero. Seed 42 leaves one active value. The last layer can return a negative number. Neither run measures prediction quality.

All 30 [algebra](tests/test_algebra.py) and [layer](tests/test_layer.py) tests passed with the optional packages present.

## 9. Production approach

[compare.py](compare.py) uses [optional packages](requirements.txt) already present in the learning environment. On a fresh environment, install them with the project interpreter on Python 3.12 or newer for the full comparison.

```powershell
& $python -B "$lab\compare.py"
& $python -B "$lab\compare.py" --torch
```

```text
NumPy 2.5.5 | products, bias, inverse, solve and both seeds passed
PyTorch 2.15.0+cpu | linear and ReLU passed on CPU
```

NumPy confirms both products, the erroneous broadcast, the two inverses and both seeded passes. [PyTorch Linear](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) stores weights in output-by-input order and accepts a one-dimensional bias of length p. The local row (1, p) becomes a vector (p,) at that boundary.

When recovering an input from a square full-rank system, [NumPy solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) solves the equations directly. A determinant close to zero can reflect scaling. An exact zero test in floating point can also miss a near dependency. Use established numerical routines and check reconstruction error. The cofactor implementation is for tracing small calculations.

## 10. Real-world applications

A Java batch endpoint can attach a request ID to each row and define the feature order in a versioned schema. Test a single request, a batch whose size equals the number of outputs and a different batch size. For this per-example layer, moving an example between positions must only move its result. Compare values by ID before and after activation, since clipping can hide an error.

[Matrix explanation guide](outputs/prompt-matrix-operations.md) · [Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/vectors-matrices-operations) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/02-vectors-matrices-operations/code/matrices.py)

[Previous · Linear Algebra Intuition](../01-linear-algebra-intuition/README.md) · [Next · Matrix Transformations & Eigenvalues](../03-matrix-transformations/README.md)
