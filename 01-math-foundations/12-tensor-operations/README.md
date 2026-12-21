# 12 · Tensor Operations

[Course map](../../ROADMAP.md#phase-01) · [Application](main.py) · [Axis guide](outputs/prompt-tensor-shapes.md) · [Debugging prompt](outputs/prompt-tensor-debugger.md)

## 1. The problem

Two tickets have predictions 0.8 and 0.2. The corresponding labels are 1 and 0. In the [debugging lab](../../00-setup-and-tooling/12-debugging-and-profiling/README.md) the measured mean squared error changed from 0.34 to 0.04 without changing a prediction. Here we reproduce the bug from first principles.

The same problem hides in the [previous image experiment](../11-singular-value-decomposition/README.md). A program can draw 48 digits in a grid, preserve every pixel value and still scramble the image. Both failures come from losing the meaning of an axis. A useful contract states what an index identifies, which coordinates should meet, and which coordinates should be combined.

## 2. The concept

In this lab a tensor is a rectangular array of numbers with a uniform type. A shape specifies the length of each axis. Indices and axis numbers start at zero.

| Object | Shape | Axis interpretation | Elements |
|---|---|---|---:|
| Scalar | `()` | One value with no axes | 1 |
| Vector | `(3,)` | Feature | 3 |
| Matrix | `(2, 3)` | Example, feature | 6 |
| Sequences | `(2, 3, 4)` | Example, position, feature | 24 |
| Grayscale batch | `(48, 1, 28, 28)` | Image, channel, row, column | 37,632 |
| Color batch | `(32, 3, 224, 224)` | Image, channel, row, column | 4,816,896 |

**Order** or **ndim** counts axes. This code calls it `rank`. The matrix rank from SVD counts independent directions. A 2 by 3 matrix of ones has two axes and matrix rank one. A scalar has one value and an empty product of lengths equal to one. A shape of `(0,)` has one axis and zero values.

Additional metadata matters. The dtype specifies the representation of each value. The device determines where operations run. A stride tells us how far to advance in storage for one step along an axis. A view gives the same storage another interpretation. Two tensors can have identical shapes and different strides.

### Common contracts

- NCHW and NHWC place the channel axis before or after the spatial axes. N is the batch size. C, H and W count channels, rows and columns. Converting logical axes and requesting a specific physical memory format are separate operations.
- `(B, T, D)` describes B sequences of T positions with D features per position. A mask marking valid positions can have shape `(B, T)`.
- A table of embeddings has shape `(vocabulary, features)`. A row lookup for each position adds a feature axis to the index shape. A typical linear weight table stores `(outputs, inputs)`. A standard ungrouped image kernel stores `(outputs, input_channels, kernel_height, kernel_width)`.

## 3. Under the hood

### A flat buffer can have several views

Start with the six values `[1, 2, 3, 4, 5, 6]`. The original matrix has two rows of three. A step down moves three storage positions, a step right moves one. With rows stored consecutively the strides are `(3, 1)`. Storing the same matrix by columns would give `[1, 4, 2, 5, 3, 6]` with strides `(1, 2)`.

| Operation on the original | Shape | Strides in elements | Rows in logical order | Value at `[1, 0]` |
|---|---|---|---|---:|
| Input | (2, 3) | (3, 1) | [1, 2, 3], [4, 5, 6] | 4 |
| Reshape | (3, 2) | (2, 1) | [1, 2], [3, 4], [5, 6] | 3 |
| Transpose | (3, 2) | (1, 3) | [1, 4], [2, 5], [3, 6] | 2 |

All three rows of the table describe the same six storage cells. Reshape preserves the current logical traversal. Transpose exchanges the roles of two axes. A general permutation says which old axis supplies each new axis. In `x.permute((0, 2, 3, 1))`, the new last axis is the old channel axis.

A row-major contiguous tensor visits storage in order when its last index changes fastest. Length-one axes permit arbitrary strides because their only index is zero. Transposing a matrix with two nontrivial axes typically breaks row-major contiguity. Flattening the transposed matrix must yield `[1, 4, 2, 5, 3, 6]`. A contiguous copy supplies that order here.

### Shape changes

| Operation in this lab | Example | Invariant |
|---|---|---|
| `reshape((6, -1))` | (2, 3, 4) → (6, 4) | Element count and logical sequence |
| `flatten(1)` | (2, 3, 4) → (2, 12) | Each example stays separate |
| `unsqueeze(-1)` | (2, 3) → (2, 3, 1) | Adds a unit axis |
| `squeeze(1)` | (1, 1, 28, 28) → (1, 28, 28) | Keeps the single example |
| `transpose(0, 1)` | (2, 3) → (3, 2) | Each value follows its swapped coordinates |
| `permute((0, 3, 1, 2))` | (2, 4, 5, 3) → (2, 3, 4, 5) | NHWC becomes NCHW |

Only one missing length can be inferred. For 24 elements and a known length of 6 the missing length is 24 / 6 = 4. A shape of `(0, -1)` for zero elements has many possible answers. The implementation rejects that ambiguity. A bare `squeeze()` removes every length-one axis, including a batch of one.

### Broadcasting

Align the shapes on the right and pad the shorter one on the left with ones. Equal lengths pass through. If one length is one, use the other length. This includes expanding a singleton to an empty axis. Reject all other unequal pairs.

```text
left      8   1   6   1
right     1   7   1   5
result    8   7   6   5
```

A broadcast view gives each expanded axis stride zero. For a column `[[1], [2], [3]]` expanded to `(3, 4)`, the element strides become `(1, 0)`. Every column of row 1 reads storage cell 1. Twelve logical entries need only three source numbers. An element-wise operation still allocates its result. Making expanded views read-only prevents a write through one index from unexpectedly changing several other positions.

## 4. Mathematics

### Compute the address

Let $r$ count axes, $n_a$ be the length of axis $a$, $s_a$ its stride in elements, $i_a$ a zero-based coordinate, and $o$ the starting offset. With $N$ logical values,

```math
N=\prod_{a=0}^{r-1} n_a,\qquad
p=o+\sum_{a=0}^{r-1} i_a s_a.
```

The product counts independent choices. The sum adds the displacement along each axis. The lab's views all start at $o=0$. A general slice may start elsewhere. For ordinary row-major storage the last stride is one and each earlier stride multiplies the next stride by the next length.

For `(2, 3, 4)` the last stride is 1, the middle stride is $4\times1=4$, and the first stride is $3\times4=12$. The coordinate `[1, 2, 3]` has address

```math
p=1(12)+2(4)+3(1)=12+8+3=23.
```

This is the last of $2\times3\times4=24$ values. For a packed float32 array it starts at byte $23\times4=92$. A Python tuple of floats has a different physical representation.

### The four ticket errors

Aligning predictions of shape `(2, 1)` with labels of shape `(2,)` produces `(2, 2)`. Row $i$ is prediction $i$ and column $j$ is label $j$. Thus $E_{ij}=p_i-y_j$.

```math
E=
\begin{bmatrix}
0.8-1 & 0.8-0\\
0.2-1 & 0.2-0
\end{bmatrix}
=
\begin{bmatrix}
-0.2 & 0.8\\
-0.8 & 0.2
\end{bmatrix}.
```

The mean of all four squared errors is $(0.04+0.64+0.64+0.04)/4=1.36/4=0.34$. For aligned examples, squeeze only the trailing unit axis. Subtraction now pairs prediction $i$ with label $i$. The two squared errors average to $(0.04+0.04)/2=0.04$. Equal lengths assume the same example order. Check IDs before pairing data from different services.

### Element-wise arithmetic and reduction

For aligned arrays the element-wise product keeps both coordinates, $Z_{ij}=X_{ij}Y_{ij}$. A reduction combines coordinates on a chosen axis. For the matrix with rows [1, 2, 3] and [4, 5, 6], summing over axis 0 produces [5, 7, 9]. Summing over axis 1 produces [6, 15]. Keeping axis 1 as a singleton gives shape `(2, 1)` for a later broadcast across columns.

The mean of each channel over spatial axes 2 and 3 is

```math
P_{bc}=\frac{1}{HW}\sum_{h=0}^{H-1}\sum_{w=0}^{W-1}X_{bchw}.
```

Here $b,c,h,w$ index the batch, channel, row and column. The second channel in our example contains 7 through 12. Its scaled mean is $(7+8+9+10+11+12)\times10/6=57\times10/6=95$.

For sequences let $M_{bt}$ equal one for a usable position $t$ and zero for padding. For each feature $d$,

```math
P_{bd}=\frac{\sum_t M_{bt}X_{btd}}{\sum_t M_{bt}}.
```

The first example has vectors [2, 4], [6, 8], [90, 90] and mask [1, 1, 0]. The numerator is [8, 12] and the divisor is 2. The output is [4, 6]. The implementation expects finite padding and rejects an entirely masked sequence.

### Einstein summation

Read `ik,kj->ij` as two inputs with a matching coordinate $k$. Each output position keeps $i$ and $j$. Labels absent from the output are summed. For inner length $K$,

```math
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}.
```

For A with rows [1, 2, 3] and [4, 5, 6], and B with rows [1, 2], [3, 4], [5, 6],

```math
AB=\begin{bmatrix}
1(1)+2(3)+3(5)&1(2)+2(4)+3(6)\\
4(1)+5(3)+6(5)&4(2)+5(4)+6(6)
\end{bmatrix}
=\begin{bmatrix}22&28\\49&64\end{bmatrix}.
```

| Expression | Meaning |
|---|---|
| `i,i->` | Dot product with a scalar output |
| `i,j->ij` | Outer product with two free indices |
| `ij,ij->ij` | Element-wise product |
| `ij,ij->` | Sum of matched products, squared Frobenius norm for identical inputs |
| `ij->ji` | Exchange rows and columns |
| `ii->i` and `ii->` | Diagonal and its sum, the trace |
| `ij->i` and `ij->j` | Row sums and column sums |
| `ij,j->i` and `ij,jk->ik` | Matrix-vector and matrix-matrix products |
| `bij,bjk->bik` | A separate matrix product for each batch item |
| `ijk,jkl->il` | Contract two indices |
| `i,ij,j->` | Bilinear form with three inputs |

A repeated label within one operand ties two indices together. The output of `ii->i` visits only entries [0, 0], [1, 1] and so on. The shared batch label in `bij,bjk->bik` survives, so distinct examples never mix.

## 5. Visualization

The scale vector [1, 10, 100] can match either width or channels in our example. The width happens to equal the channel count. Both computations run. At `[0, 1, 0, 2]` the value 9 picks the last column's factor 100 or the second channel's factor 10.

![A highlighted input becomes 900 when scaled by width and 90 when scaled by channel](outputs/channels.png)

The same mistake often becomes obvious if we change the width to five. The raw three-entry vector no longer broadcasts with the last axis. Using distinct lengths while debugging helps expose accidental alignment.

## 6. Build from scratch

The [tensor implementation](tensor.py) and [contractions](operations.py) use only the Python standard library. The following example runs with the lesson directory on the Python module search path.

```python
from operations import einsum
from tensor import Tensor, tensor

a = Tensor(range(1, 7), (2, 3))
b = a.transpose(0, 1)
assert b.storage is a.storage
assert a.reshape((3, 2))[1, 0] == 3
assert b[1, 0] == 2

col = tensor([1, 2, 3]).unsqueeze(1)
row = tensor([10, 20, 30, 40]).unsqueeze(0)
grid = col + row
assert grid.shape == (3, 4) and grid[2, 3] == 43
assert einsum("ij,ij->", a, a)[()] == 91
```

Start by walking the dimensions backwards to compute row-major strides. Translate each requested coordinate to a storage position. Reorder the lengths and strides together to permute axes. For element-wise operations, compute a common shape, construct two read-only broadcast views, and iterate over output coordinates.

For `einsum`, parse one label per input axis. Record how many values each label can take. Allocate a zero-filled result with axes in the output order. Visit each assignment of all labels, multiply the selected input entries, and accumulate the product at the output coordinate. Assignments that differ only on an omitted label accumulate into the same cell.

## 7. Code explanation

- `tensor(data)` checks rectangularity while collecting scalar values. `Tensor(values, shape)` accepts a flat iterable. Both store Python floats in an immutable tuple. A scalar uses `x[()]`. Partial indexing and arbitrary slicing are outside this small implementation.
- `offset` validates each coordinate before normalizing negative indices. This prevents a bad column index from wrapping into the following row. A scalar has position zero.
- `_view` changes metadata for an existing storage tuple. `permute`, `transpose`, `squeeze` and `unsqueeze` all use it. The explicit squeeze of a non-unit axis leaves it intact here. NumPy raises for that case.
- `reshape` returns the input for an unchanged shape. It reuses contiguous storage on a shape change and copies a non-contiguous traversal in logical order. This conservative rule can copy when a library can still find a legal view.
- `broadcast_to` expands by setting strides to zero. `_binary` allocates the output. `_reduce` drops selected coordinates from its output address, allowing several input values to contribute to one result. `keepdims=True` restores a length-one axis for each reduction.
- `einsum` accepts explicit arrows, ASCII index letters and equal lengths for shared labels. It supports repeated diagonal labels and multiple operands. It omits ellipses, implicit outputs, singleton expansion within a label and optimized contraction planning.
- `masked_mean` guards against invalid masks. `attention_shapes` only computes the expected lengths. `attention_trace` performs the arithmetic and checks those lengths against the measured intermediates.

### Java connection

A Java `double[][]` is an array of row references. Rows may even have different lengths. A closer model for a packed tensor is a `double[]` plus a shape, strides and a starting offset. Check index bounds, layout, dtype and byte order when crossing a service boundary. A Java record containing arrays needs defensive handling of its mutable contents. Here a frozen dataclass and tuples protect shared views. A tuple still holds references to Python objects, so a packed float32 byte estimate does not describe its heap usage.

### Cost

Let $r$ count axes, $N$ be the input element count, $P$ the output element count, and $L$ the sum of all input and output label counts in a contraction. These costs count explicit Python index work.

| Operation | Time | Main extra storage |
|---|---|---|
| Read one coordinate | $O(r)$ | Constant beyond supplied coordinates |
| Reorder axes, expand or reshape contiguous storage | $O(r)$ | $O(r)$ metadata |
| Flatten a transposed array with a copy | $O(Nr)$ | $O(N)$ values |
| Element-wise operation on broadcast inputs | $O(Pr)$ | $O(P)$ values |
| Reduction | $O(Nr+P)$ | $O(P)$ values |
| Direct contraction with unique label lengths $n_a$ | $O(L\prod_a n_a + P)$ | Output plus index bookkeeping |

The teaching iterator uses `itertools.product`, which also pools each axis range and uses space proportional to the sum of the iterated lengths. With bounded rank the cost of a batch product `bij,bjk->bik` is $O(BIJK)$. For B = 32, I = 128, J = 64, K = 128, this is $32\times128\times64\times128=33,554,432$ multiply-accumulates. The output holds $32\times128\times128=524,288$ entries.

## 8. Execution

From the learning project root in Windows PowerShell, run the standard-library application and the [storage](tests/test_tensor.py) and [operation](tests/test_operations.py) tests.

```powershell
$lab = '.\01-math-foundations\12-tensor-operations'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
```

The [application](main.py) produced these results.

```text
All pairs: error shape=(2, 2)  MSE=0.34
Aligned: error shape=(2,)  MSE=0.04
Input: shape=(2, 3)  strides=(3, 1)  shared=True  [1, 0]=4
(1, 2, 3, 4, 5, 6)
Reshape: shape=(3, 2)  strides=(2, 1)  shared=True  [1, 0]=3
(1, 2, 3, 4, 5, 6)
Transpose: shape=(3, 2)  strides=(1, 3)  shared=True  [1, 0]=2
(1, 4, 2, 5, 3, 6)
Flatten transposed: shared=False
Round trip: (2, 3, 4)  strides=(12, 4, 1)  [1, 2, 3]=23
Both images: (1, 3, 2, 3)  at [0, 1, 0, 2] input=9  width=900  channel=90
Channel means: (3.5, 95.0, 1550.0)
Grid: (3, 1) + (1, 4) -> (3, 4)  last=43
Pairwise distances: (4.0, 3.0, 3.0, 4.0)
Masked means: (2, 2)  (4.0, 6.0, 5.0, 7.0)
Product: (2, 2)  (22.0, 28.0, 49.0, 64.0)
Batched product: (2, 2, 2)  (22.0, 28.0, 49.0, 64.0, 220.0, 244.0, 301.0, 334.0)
Shape trace
  input      (2, 8, 64)
  projection (2, 8, 64)
  split      (2, 8, 4, 16)
  heads      (2, 4, 8, 16)
  scores     (2, 4, 8, 8)
  weights    (2, 4, 8, 8)
  weighted   (2, 4, 8, 16)
  restore    (2, 8, 4, 16)
  merge      (2, 8, 64)
  output     (2, 8, 64)
```

All 48 tests passed in both modes. Coverage includes all 24 permutations of four distinct axis positions, empty and singleton dimensions, ragged input, invalid indices and label lengths, inferred widths, view sharing, read-only expansion, a masked sequence with no valid positions and a case where the number of heads equals the sequence length. Running the suite twice counts once.

## 9. Production approach

Use the installed [optional dependencies](requirements.txt) for the library checks and image examples. The data verifier reuses the Lesson 10 cache and can fetch the public MNIST training archive if it is missing.

```powershell
& $python -B -S ".\01-math-foundations\10-dimensionality-reduction\dataset.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\images.py"
& $python -B "$lab\figures.py"
```

### NumPy and PyTorch

```python
import numpy as np
import torch

x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
t = torch.from_numpy(x)
np.testing.assert_array_equal(x.transpose(1, 0), t.transpose(0, 1).numpy())
np.testing.assert_array_equal(x.transpose(0, 1), x)
assert np.shares_memory(x, x.T)
assert torch.equal(t.T.reshape(-1), t.T.contiguous().view(-1))

images = torch.arange(1, 19, dtype=torch.float32).reshape(1, 3, 2, 3)
scaled = images * torch.tensor([1, 10, 100]).reshape(1, 3, 1, 1)
assert scaled[0, 1, 0, 2].item() == 90
```

The [comparison program](compare.py) checks actual values against both libraries on CPU. The incompatible pairs are checked against NumPy's rejection behavior. The supported pairs are compared with both libraries. The trace uses the course's seeded inputs with independent batched matrix products.

```text
NumPy strides in bytes: (12, 4) -> (4, 12)
PyTorch strides in elements: (3, 1) -> (1, 3)
Transposed view(-1) rejected as expected.
Non-contiguous (6, 2) accepts view(-1) with stride (2,).
Row-major and column-major buffers: [1, 2, 3, 4, 5, 6] [1, 4, 2, 5, 3, 6]
Broadcast grid: 94 valid, 50 incompatible shape pairs.
Width and channel scaling, distances, masked and multi-axis means agree.
Einsum: 18 expressions agree. Max NumPy gap=8.88e-16
Trace: 64 normalized rows. Final shape=(2, 8, 64)  max NumPy gap=1.56e-17
```

- [NumPy transpose](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html) receives the complete axis order. In two dimensions `a.transpose(0, 1)` therefore preserves the order. PyTorch's `transpose(0, 1)` swaps the two specified axes. For a stack of matrices, swap only the last two axes when the batch must stay in front.
- [PyTorch view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html) requires compatible strides for the requested grouping. Merging adjacent nontrivial dimensions requires $s_i=n_{i+1}s_{i+1}$. The transposed matrix has strides (1, 3) and shape (3, 2), so $1\ne2\times3$. In the strided slice of shape (4, 3), $6=3\times2$ allows a flat view with stride 2. Use `reshape` when a copy is acceptable. Request contiguous storage explicitly when required by the consumer.
- [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) already aligns a bias of shape `(D,)` to the last axis of `(B, T, D)`. Extra leading ones are optional there. A channel scale for NCHW needs the trailing singleton spatial axes.
- [NumPy einsum](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) supports a broader notation and contraction order optimization. Prefer clear matrix multiplication when it expresses the intended operation. For complex expressions, compare values to a simple baseline.
- A packed `(32, 3, 224, 224)` float32 input occupies $4,816,896\times4=19,267,584$ bytes, or 18.375 MiB. This excludes temporary arrays and allocator overhead. In a service, validate known example IDs and a few coordinates before flattening or reducing. Measure copies with the actual inference runtime.

## 10. Real-world applications

### Restore the SVD digit grid

The [image program](images.py) reuses the same 48 training scans as Lesson 11. Each digit has 28 rows and 28 columns. We need six rows of eight digits. The output row joins the tile row and pixel row. The output column joins the tile column and pixel column.

```text
(B, H, W)                   (48, 28, 28)
(tileY, tileX, H, W)        (6, 8, 28, 28)
(tileY, H, tileX, W)        (6, 28, 8, 28)
(tileY * H, tileX * W)      (168, 224)
```

The pixel at local row $h$ and column $w$ in tile $(u,v)$ must land at $(28u+h,28v+w)$. For tile (1, 2) and pixel (3, 4), that is (31, 60). The original digit index is $8u+v=10$. The middle swap places the correct axes side by side for merging.

![The same values form readable digits after a swap and broken strips after a direct reshape](outputs/digits.png)

```text
Digit batch: (48, 28, 28) -> grid (168, 224) -> (48, 28, 28)
Pixel counts and histograms agree for both grids: 37632 pixels.
Wrong positions: reshape alone=11088 (29.46%), permute then reshape=0
Exact round trip: 48/48 digits.
```

The ground truth comes from independently stacking complete images. The count measures positions with different intensities. Some moved pixels have equal intensities, especially in the background. The correct path also recovers every input digit in order.

### Pairwise distances and sequence pooling

For point sets `(M, D)` and `(N, D)`, insert axes to obtain `(M, 1, D)` and `(1, N, D)`. Subtract to get `(M, N, D)`. Square, sum over features and take a square root to obtain `(M, N)`. The distance between [0, 0] and [0, 4] is $\sqrt{0^2+(-4)^2}=4$. All pairs are intentional here. For large sets, limit the intermediate by processing blocks.

A sequence mean reduces time while preserving the batch and feature axes. A mask of shape `(B, T, 1)` applies one decision per position to all features. For images, averaging over height and width gives one value per image and channel. Changing the reduction axes changes the question being answered.

### Following axes through the course example

This is a shape and value check for a small, untrained, unmasked calculation. The forward path uses B = 2 examples, T = 8 positions, E = 64 features, H = 4 heads and D = 16 features per head. Here H denotes heads. The index $s$ denotes a source position and $t$ denotes a query position. Both have length 8.

| Stage | Operation | Shape |
|---|---|---|
| Input and three projections | Each `bte,ef->btf` uses a separate 64 by 64 matrix | (2, 8, 64) |
| Split features | Replace 64 with 4 × 16 | (2, 8, 4, 16) |
| Move heads before time | Swap axes 1 and 2 for Q, K and V | (2, 4, 8, 16) |
| Compare positions | `bhtd,bhsd->bhts` divided by $\sqrt{16}=4$ | (2, 4, 8, 8) |
| Normalize | Softmax over the last axis $s$ | (2, 4, 8, 8) |
| Combine values | `bhts,bhsd->bhtd` | (2, 4, 8, 16) |
| Restore positions | Swap axes 1 and 2 | (2, 8, 4, 16) |
| Merge and project | Merge the last two axes, then multiply by a 64 by 64 matrix | (2, 8, 64) |

The first contraction sums over the 16 features. The second sums over the eight source positions. There are $2\times4\times8=64$ rows that should each sum to one after normalization. Splitting or merging heads by reshape alone would mix position and head identities. A larger example with 16 batches, 12 heads and 512 positions would need $16\times12\times512^2\times4=201,326,592$ bytes (192 MiB) for one materialized float32 score array.

The lab checks tensor operations only. No training, accelerator benchmark, serving endpoint or live data was involved.

### Reference notes

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/tensor-operations), [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/12-tensor-operations/docs/en.md), [Python program](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/12-tensor-operations/code/tensors.py), [TypeScript port](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/12-tensor-operations/code/tensors.ts) and two output prompts informed the scope. The Python reference copies data during scratch reshape and permutation and delegates general broadcasting and einsum to NumPy in the demonstrations. The TypeScript port includes an explicit labelled contraction on its array type. This implementation uses stride-based views and executes both operations in standard Python. The library checks above clarify the axis-order, bias and view caveats in the course examples.

[Previous · Singular Value Decomposition](../11-singular-value-decomposition/README.md) · [Next · Numerical Stability](../13-numerical-stability/README.md)
