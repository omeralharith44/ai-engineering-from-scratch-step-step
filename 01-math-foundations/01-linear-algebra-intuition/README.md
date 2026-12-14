# 01 · Linear Algebra Intuition

[Phase 01](../../ROADMAP.md#phase-01) · [Incident search](main.py) · [Geometry](geometry.py) · [Library checks](compare.py) · [Diagram](outputs/projections.svg)

## 1. The problem

An incident search service receives a five-minute window with three retries and four timeouts. It should retrieve a past incident with a similar **mix** of events. The archive contains an exact match. A first implementation gives that match second place.

| Window | Retries | Timeouts | Raw score |
|---|---:|---:|---:|
| Query | 3 | 4 | — |
| A | 3 | 4 | 25 |
| B | 10 | 0 | 30 |

The scoring code multiplies matching fields and adds the products. Ten retries alone outweigh a perfect match. This lab traces that result, changes the metric and uses the same numbers to build a small linear layer. All windows are synthetic. A retry and a timeout can describe the same request.

[The previous lab](../../00-setup-and-tooling/13-python-for-ai-engineering/README.md) showed how the units of **one column** can change distances. Here both counters keep their units. We want to know what happens when the **whole vector** grows.

## 2. The concept

Imagine graph paper. Label the horizontal axis retries and the vertical axis timeouts. Start at the origin (0, 0). Move three squares right and four up. The endpoint records a window. The straight arrow to that endpoint describes both a direction and a length.

- A **scalar** is one number. Multiplying an arrow by the scalar 2 doubles each coordinate.
- A **vector** is an ordered collection of coordinates. The order here is always (retries, timeouts). Its **dimension** is the number of coordinates. Swapping them changes the meaning.
- The **direction** describes the ratio between these two counts. The **magnitude** is the straight-line length. It differs from the sum of counts.
- A **matrix** is a rectangular arrangement of numbers. A data matrix can store one window per row. Acting on a vector, a matrix can also describe a transformation.

An incident at (6, 8) is twice as far from the origin as (3, 4), along the same ray. Both have three retries for every four timeouts. Their different volumes may matter for capacity planning. Here the retrieval objective is to match the pattern.

## 3. Under the hood

1. Map the named fields into the agreed order. Exclude the record ID.
2. Draw the query and both candidates from the same origin. A lands on the query. B goes farther along the horizontal axis.
3. To score raw alignment, multiply corresponding coordinates and sum. The result is one scalar per candidate.
4. To score direction alone, first shorten or stretch each nonzero arrow to length one. Apply the same multiplication and sum to these **unit vectors**.
5. Rank by descending score. If a window is (0, 0), the direction is undefined. Route it separately or reject it before this calculation.

There are two different operations called scaling here. Training-set standardization uses a mean and a spread **per feature**, across rows. Unit normalization divides **one row** by its own length. The latter cannot undo a change of units in just one column.

## 4. Mathematics

### Coordinates, length and normalization

Let `a = (3, 4)` denote the query and `b = (10, 0)` denote B. Adding arrows places the tail of the second at the tip of the first. Subtracting gives a displacement. Scalar multiplication scales both steps by the same factor.

```text
a + b = (3 + 10, 4 + 0) = (13, 4)
a - b = (3 - 10, 4 - 0) = (-7, 4)
2a    = (2 × 3, 2 × 4) = (6, 8)
```

The two steps along the axes form a right triangle. The square on the diagonal has the combined area of the squares on the two legs. This is the Pythagorean theorem. The double bars mean length. A square means multiply a number by itself. The square root selects the nonnegative length whose square gives the area.

```text
‖a‖² = 3² + 4² = 3 × 3 + 4 × 4 = 9 + 16 = 25
‖a‖  = √25 = 5
‖b‖  = √(10² + 0²) = √(100 + 0) = 10
```

Dividing each coordinate by the same positive number preserves the direction. Dividing by the length makes the new length one. A hat marks a unit vector.

```text
â = a / ‖a‖ = (3/5, 4/5) = (0.6, 0.8)
‖â‖ = √(0.6² + 0.8²) = √(0.36 + 0.64) = √1 = 1
b̂ = b / ‖b‖ = (10/10, 0/10) = (1, 0)
```

The zero vector has length zero. Dividing by it would require division by zero.

### Dot product, angle and cosine

For a horizontal unit arrow, only the horizontal component of the query contributes. For a tilted reference direction, both steps contribute. The dot product adds those contributions. The symbol `·` denotes the dot product and `×` denotes ordinary multiplication of numbers here.

```math
a \cdot b = \sum_{i=1}^{d} a_i b_i
```

The vectors have the same dimension `d`. The index `i` runs from 1 to `d`. The symbol `Σ` means add the terms. Each term multiplies the two coordinates at index `i`. Candidate A equals the query.

```text
a · a = 3 × 3  + 4 × 4 =  9 + 16 = 25
a · b = 3 × 10 + 4 × 0 = 30 +  0 = 30
```

To see how the angle enters, let `θ` be the smaller angle between the nonzero arrows. For an acute angle, cosine is the adjacent side divided by the diagonal of a right triangle. In our picture the side along B is 3 and the diagonal is 5. The ratio is 3/5. For larger angles the component along B can be negative.

Here is why the same idea works on a tilted line. Compute the squared distance between the tips in two ways. First, expand the square of each coordinate difference. The identity `(x - y)² = x² - 2xy + y²` follows by multiplying the two copies of `(x - y)`.

```text
‖a - b‖² = (3 - 10)² + (4 - 0)² = 49 + 16 = 65
         = ‖a‖² + ‖b‖² - 2(a · b) = 25 + 100 - 60 = 65
```

Now measure along B and perpendicular to it. Call the signed length along B `s = ‖a‖ cos θ` and the perpendicular length `h`. The triangle to the query gives `s² + h² = ‖a‖²`. The triangle between tips has sides `‖b‖ - s` in signed coordinates and `h`.

```text
‖a - b‖² = (‖b‖ - s)² + h²
         = ‖b‖² - 2‖b‖s + s² + h²
         = ‖b‖² + ‖a‖² - 2‖b‖‖a‖ cos θ
```

Cancel the equal squared lengths on both sides and divide by -2. The dot product contains **both lengths** and the **angle**. Dividing by the lengths isolates the cosine.

```text
a · b = ‖a‖ ‖b‖ cos θ
cos θ = (a · b) / (‖a‖ ‖b‖) = â · b̂
A     = 25 / (5 × 5)  = 25 / 25 = 1
B     = 30 / (5 × 10) = 30 / 50 = 0.6
θ     = arccos(0.6) ≈ 53.13 degrees
```

The inverse cosine, `arccos`, returns the angle for a given cosine. The symbol `≈` indicates rounding. The cosine is 1 for the same direction, 0 for perpendicular arrows and -1 for opposite directions. A positive dot product between nonzero vectors means an acute angle or the same direction. A negative one means an obtuse angle or opposite directions. Only nonnegative values occur in this count example.

**Prediction before changing B.** Shorten B to (2, 0). The raw score becomes `3 × 2 + 4 × 0 = 6 + 0 = 6`. Its cosine stays `6 / (5 × 2) = 6 / 10 = 0.6`. The winner under the raw metric changes.

### Projection and residual

Imagine sliding a point along the infinite line through B and the origin. The closest point to the query is the foot of a perpendicular. Moving that point any distance along the line adds a positive square to the squared distance. That is why the perpendicular gives the minimum.

Let `p` be the closest point as a vector, `t` a scalar specifying how many copies of B to take, and `r` the remaining displacement from `p` to `a`. Perpendicular vectors have zero dot product. Distribute the dot product over subtraction and solve for `t`.

```text
p = t b                         Every point on the line has this form.
r = a - p = a - t b
0 = r · b = (a - t b) · b
0 = a · b - t (b · b)
t (b · b) = a · b
t = (a · b) / (b · b)           The direction b must be nonzero.
```

For B, `t` is a fraction of an arrow of length ten. The projected length is three.

```text
b · b = 10 × 10 + 0 × 0 = 100
t = 30 / 100 = 0.3
p = 0.3 × (10, 0) = (3, 0)
r = (3 - 3, 4 - 0) = (0, 4)
r · b = 0 × 10 + 4 × 0 = 0 + 0 = 0
p + r = (3 + 0, 0 + 4) = (3, 4)
```

With B shortened to (2, 0), `t = 6 / (2 × 2 + 0 × 0) = 6 / 4 = 1.5`. The tip of the projection lies beyond B. The line is unchanged, so `p = 1.5 × (2, 0) = (3, 0)`.

For a tilted direction `c = (1, 1)`, every point on the line has equal coordinates. Projecting gives the nearest equal-count point. A fractional answer is valid in this geometric space.

```text
a · c = 3 × 1 + 4 × 1 = 3 + 4 = 7
c · c = 1 × 1 + 1 × 1 = 1 + 1 = 2
t = 7 / 2 = 3.5
p = 3.5 × (1, 1) = (3.5, 3.5)
r = (3 - 3.5, 4 - 3.5) = (-0.5, 0.5)
r · c = -0.5 × 1 + 0.5 × 1 = 0
```

### Matrices as transformations

We want two signals from a window, the total counter value and the retry count minus the timeout count. Create an intermediate third feature for the sum, then read the signals. Treat the input as a column. A matrix of shape `m × n` has `m` rows and `n` columns. It takes `n` coordinates and produces `m`. Each output is the dot product of one row with the input.

```math
F = \begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\quad
W = \begin{bmatrix}0&0&1\\1&-1&0\end{bmatrix},\quad
z = Fa,\quad y = Wz
```

Here `F` expands the input, `z` is the intermediate vector, `W` holds fixed weights and `y` is the output. A zero weight ignores a field. A negative weight subtracts its contribution.

```text
z₁ = 1 × 3 + 0 × 4 = 3 + 0 = 3
z₂ = 0 × 3 + 1 × 4 = 0 + 4 = 4
z₃ = 1 × 3 + 1 × 4 = 3 + 4 = 7
y₁ = 0 × 3 + 0 × 4 + 1 × 7 = 0 + 0 + 7 = 7
y₂ = 1 × 3 - 1 × 4 + 0 × 7 = 3 - 4 + 0 = -1
```

Why **linear**? Combining two inputs before the transformation gives the same result as transforming them separately and adding. Scaling an input also scales the result by the same factor. Both facts follow by distributing multiplication in each row. In particular, `F(3, 4)` is three copies of its first column plus four of its second.

Matrix multiplication combines these two actions. Each column of `F` is the response to a single input axis. Apply `W` to each such column to find the columns of the combined matrix. The shared dimension is 3. The **transpose** `Fᵀ` turns columns into rows, which makes them easy to iterate over.

```text
Fᵀ = ((1, 0, 1), (0, 1, 1))
(WF)₁₁ = 0 × 1 + 0 × 0 + 1 × 1 = 0 + 0 + 1 = 1
(WF)₁₂ = 0 × 0 + 0 × 1 + 1 × 1 = 0 + 0 + 1 = 1
(WF)₂₁ = 1 × 1 - 1 × 0 + 0 × 1 = 1 - 0 + 0 = 1
(WF)₂₂ = 1 × 0 - 1 × 1 + 0 × 1 = 0 - 1 + 0 = -1
(WF)a = (3 + 4, 3 - 4) = (7, -1) = W(Fa)
```

The first subscript identifies a row and the second a column. The product `WF` applies `F` first. Reversing the order gives a 3 × 3 transformation with a different input contract. For a purely geometric example, rows (0, -1) and (1, 0) send (3, 4) to (0 - 4, 3 + 0) = (-4, 3), a counterclockwise quarter turn. The negative coordinate is a transformed value, outside the domain of raw counts.

### Independence, span, basis and rank

A **linear combination** scales some vectors and adds them. Their **span** is every vector reachable that way using real scalars. A collection is **independent** when no member can be built from the others. A **basis** is an independent collection that spans the space of interest. Its size is the dimension of that space.

Consider this data matrix `D`. Each row is a window after expansion. The third column is the sum of the first two. No new measurement was taken.

```text
      retries  timeouts  sum
row 1     1       0       1
row 2     0       1       1
row 3     3       4       7
```

Subtract multiples of earlier rows to expose the dependence. A **pivot** is a nonzero entry we use to eliminate entries below it in its column.

```text
row 3 - 3 × row 1 = (3 - 3, 4 - 0, 7 - 3) = (0, 4, 4)
new row 3 - 4 × row 2 = (0 - 0, 4 - 4, 4 - 4) = (0, 0, 0)
```

Two pivots remain. The **rank** is 2, the number of independent rows and also the number of independent columns. It cannot exceed the smaller matrix dimension. Three columns in this matrix span a plane through the origin. The rows span a plane too, with third coordinate equal to the first plus the second. Rows 1 and 2 form a basis of that row space. The point (0, 0, 1) is outside it.

When predicting the sum from these three features, both (1, 1, 0) and (0, 0, 1) give 7 for the query and agree on every expanded input. The data cannot tell us which weights produced those predictions. A rectangular matrix can have full rank and still reduce dimension. For example, the two rows of `W` are independent, yet three inputs map to two outputs.

### Gram–Schmidt

A basis need not have right angles. To measure components separately, we can build an **orthonormal basis**. Its vectors have length one and each distinct pair is perpendicular. Start with B, then the query, then their sum.

1. Normalize B to obtain `u₁ = (10/10, 0/10) = (1, 0)`.
2. Remove the query's projection along `u₁`. The remainder is `(3, 4) - (3, 0) = (0, 4)`. Its length is `√(0 + 16) = 4`. Divide by 4 to obtain `u₂ = (0, 1)`.
3. For `a + b = (13, 4)`, remove `(13, 0)` to get `(0, 4)`. Remove `(0, 4)` and get `(0, 0)`. Skip this zero remainder.
4. Check `u₁ · u₂ = 1 × 0 + 0 × 1 = 0`. Both lengths are `√1 = 1`. The same plane now has two perpendicular unit axes.

## 5. Visualization

![The projection onto the retry axis is (3, 0). Tilting the line to equal counts moves it to (3.5, 3.5).](outputs/projections.svg)

The blue arrow stays fixed. The green point is the projection. The dashed segment runs from that point to the query. Its length falls from 4 to `√(0.25 + 0.25) = √0.5 ≈ 0.7071` when we choose the diagonal. A right angle at the green point identifies the shortest route back to the query.

## 6. Build from scratch

[geometry.py](geometry.py) uses tuples and the Python standard library. [main.py](main.py) supplies the examples. The algorithm pairs coordinates, multiplies each pair and sums the products. The same operation supplies an incident score, a projection coefficient or one layer output.

```python
pairs = zip(_checked(a), _checked(b), strict=True)
result = math.fsum(x * y for x, y in pairs)
```

For projection, use the unit direction `u = b / ‖b‖`. In the formula for `t`, the denominator becomes `u · u = 1`. The signed length `a · u` times `u` gives the projected vector.

```python
direction = unit(onto)
return scale(direction, dot(a, direction))
```

Each new basis vector comes from a remainder. The modified Gram–Schmidt loop projects the **current remainder** onto the next direction. Projecting the original input again would ignore the intermediate state of this algorithm.

```python
remainder = vector
for direction in basis:
    remainder = subtract(remainder, project(remainder, direction))
```

## 7. Code explanation

- Python tuple addition concatenates. Multiplying a tuple by 2 repeats its entries. The explicit `add` and `scale` functions give numerical meaning. Java arrays also need an explicit loop or a library for these operations.
- `zip(..., strict=True)` rejects unequal lengths when consumed. A default `zip` could discard an unmatched feature. `math.fsum` consumes a generator of products and improves summation accuracy.
- `_length_parts` divides by the largest absolute coordinate before squaring. For (3, 4) the scaled length is `√(0.75² + 1²) = √1.5625 = 1.25`. Restoring the scale gives `4 × 1.25 = 5`. This avoids squaring extremely large or tiny values directly. Individual dot-product multiplications can still overflow.
- `matmul` checks inner dimensions, transposes the right operand once and pairs each row with each column. `rank` makes a working copy, scales it by the largest absolute entry and selects the largest available absolute pivot in each column. This can change the elimination order shown by hand.
- `REL_TOL = 1e-10` means one ten-billionth. Rank uses this threshold on the scaled matrix. The basis routine compares a remainder to the length of its own input vector. These are teaching choices. They can disagree for inputs with very different scales or almost repeated directions.
- A Java record can name the fields before serialization. A tuple type hint alone cannot enforce field order at runtime. With the query reversed, the sum remains 7 and the gap changes to +1.

For dimension `d`, a matrix with `m` rows and `n` columns, a right operand with `k` columns, and `s` input vectors yielding `r` basis vectors, the main costs are below. Space counts outputs and working arrays. The dot product streams terms and uses a bounded set of floating-point partial sums.

| Operation | Time | Space |
|---|---|---|
| Dot product | O(d) | O(1) for fixed precision |
| Unit vector, cosine or projection | O(d) | O(d) |
| Matrix times vector | O(mn) | O(m) |
| Matrix times matrix | O(mnk) | O(nk + mk) |
| Rank by elimination | O(mn min(m, n)) | O(mn) |
| Modified Gram–Schmidt | O(s d (r + 1)) | O(d (r + 1)) |

## 8. Execution

Run from the repository root in Windows PowerShell using the [project environment](../../README.md#quick-start). The main program needs no external packages.

```powershell
$lab = '.\01-math-foundations\01-linear-algebra-intuition'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --archive-retries 2
& $python -B -m unittest discover -s $lab -v
```

Default output from the local run

```text
Query (3, 4) | A (3, 4) | B (10, 0)
Dot | A=25.0000 B=30.0000 | first=B
Cosine | A=1.0000 B=0.6000 | first=A
Length=5 | unit=(0.6, 0.8) | angle to B=53.13 deg
Projection=(3, 0) | residual=(0, 4) | residual dot B=0.000000
Rebuilt=(3, 4) | diagonal projection=(3.5, 3.5)
Double=(6, 8) | quarter turn=(-4, 3)
Expanded=(3, 4, 7) | layer=(7, -1) | composed=(7, -1)
Feature rank=2 | independent rows=False
Basis=(1, 0), (0, 1) | lengths=1, 1 | dot=0
```

The second run returned `Dot | A=25.0000 B=6.0000 | first=A`. Cosine, angle, projection and residual stayed fixed. Running with `--archive-retries 0` deliberately exits with code 2. The [geometry tests](tests/test_geometry.py) and [application tests](tests/test_lab.py) include invalid shapes, zero directions, extreme scales and swapped fields. With both optional packages available, all 29 tests passed.

## 9. Production approach

[compare.py](compare.py) verifies the same numbers using known library operations. Use the [optional requirements](requirements.txt) on Python 3.12 or newer if the packages are missing. The default runs NumPy only. Add `--torch` for both.

```powershell
& $python -B "$lab\compare.py"
& $python -B "$lab\compare.py" --torch
```

```text
NumPy 2.5.5 | vectors, projection, products, rank and QR passed
PyTorch 2.15.0+cpu | layer=(7, -1) | dot gradient=(10, 0)
```

- NumPy uses `a @ b` for the vector dot product and `W @ z` for the layer. [Numerical rank](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html) uses singular values and a threshold. Close to a dependency, input precision and measurement noise matter.
- [Reduced QR](https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html) writes `F = QR`. The columns of `Q` are orthonormal. The upper triangular matrix `R` stores coefficients. The check reconstructs `F` and confirms that projecting with either basis gives the same plane. A sign flip can change a basis without changing its span. NumPy calls LAPACK and can use reflections to construct the factors.
- On CPU, [PyTorch Linear](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) uses one weight row per output. With row batches the formula is `X Wᵀ + bias`. This example uses no bias. For the separate dot score, increasing the query by one retry adds 10 and increasing it by one timeout adds 0. PyTorch reports those two sensitivities as the gradient. Later lessons develop the calculus.
- A service should specify the metric, units, preprocessing, zero-vector policy and tie policy. The demo resolves exact ties by archive insertion order. For repeated cosine searches, unit-normalize stored vectors once, normalize each new query and score with dot products. Preserve magnitude separately when it carries useful information.

## 10. Real-world applications

A Java incident API can send named counters and a window identifier. A Python service can retrieve similar cases by pattern and return the observed counts alongside each match. A large score alone cannot establish that an incident has the same cause.

**Embeddings** are learned vector representations. Search can use the same directional comparison when it matches the model and index configuration. A neural layer uses weighted sums like the two above and may also add a bias and apply a nonlinear function. [Attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) uses scaled query–key dot products to compute scores. The score alone is a scalar. Our orthogonal projection returns a vector.

Projection also explains why fitting can leave a perpendicular error. [LoRA](https://arxiv.org/abs/2106.09685) uses a product of smaller matrices for a weight update. If the shared dimension is two, every output of that product must lie in the span of at most two columns of the left matrix. This is the same rank constraint seen in the expanded features.

[Geometric explanation guide](outputs/prompt-linear-algebra-tutor.md) · [Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/linear-algebra-intuition) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/01-linear-algebra-intuition)

[Previous · Python for AI Engineering](../../00-setup-and-tooling/13-python-for-ai-engineering/README.md) · [Next · Vectors, Matrices & Operations](../02-vectors-matrices-operations/README.md)
