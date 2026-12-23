# 14 · Norms and Distances

[Curriculum](../../ROADMAP.md#phase-01) · [Incident search](main.py) · [Metric selection guide](outputs/prompt-distance-chooser.md)

## 1. The problem

A backend service retrieves a past incident to suggest a runbook. Each observation covers an equally long interval. The current interval has 30 retries and 40 timeouts. The archive contains six synthetic records.

| Record | Retries | Timeouts | Difference from the query |
| --- | ---: | ---: | --- |
| A | 40 | 40 | (10, 0) |
| B | 38 | 43 | (8, 3) |
| C | 60 | 80 | (30, 40) |
| D | 38 | 48 | (8, 8) |
| E | 37 | 33 | (7, -7) |
| F | 80 | 70 | (50, 30) |

Record C doubles both counts. It perfectly matches the *ratio* of events. Suggesting the same capacity limit for both intervals could be a mistake. The choice of score decides whether volume, event mix, the most displaced counter or a historically unusual combination matters.

We keep the archive, query and feature order fixed. Six scoring rules will each return a different first match. This arrangement reveals what each rule values. It cannot measure which runbook would actually help.

## 2. The concept

A vector is an ordered list of coordinates. A **norm** gives one vector a length. A **distance** compares two observations. For two points in the same vector space, subtract their coordinates to get a displacement, then measure its length. A **similarity** rewards a match with a larger score. A **dissimilarity** gives better matches smaller scores.

At B the move from the query consists of eight steps right and three steps up.

- Paying for every step costs 11. This gives the Manhattan or L1 distance.
- A straight path is the hypotenuse of a right triangle. Its Euclidean or L2 length is about 8.54.
- Two independent counters corrected in parallel at one unit per second finish in eight seconds. The maximum or L-infinity distance captures the bottleneck.

Changing seconds to milliseconds on just one axis would multiply its contribution to L1 by 1,000 and its contribution to squared L2 by 1,000,000. Even with counts on both axes, equal costs are a modeling decision. Scaling **features** across records changes coordinate weights. Normalizing **each record** to unit length discards scale within that record. These operations serve different purposes.

## 3. Under the hood

```mermaid
flowchart LR
    Q[Query and archive] --> V[Check dimensions and values]
    V --> R[Raw counts]
    V --> U[Unit directions]
    V --> H[Whiten differences]
    T[Calibration rows] --> S[Factor covariance once] --> H
    R --> M[Compute one score per ID]
    U --> M
    H --> M
    M --> K[Keep best k and break ties by ID]
    K --> O[Return IDs and original scores]
```

[main.py](main.py) keeps the scoring function beside the direction of ranking. The dot product is maximized. The other five columns are minimized, including one minus cosine. A descending sort on that last column retrieves the least aligned direction first.

For L2 and two results, A initially occupies a slot with 10. B enters with 8.544. C and D both exceed 10. E enters with 9.899 and displaces A. F cannot enter. The final pair is B then E. Keep a duplicate observation with a different ID when excluding a self-match. Equal scores are resolved by ascending ID.

## 4. Mathematics

### From length to distance

Write $x=(x_1,\ldots,x_d)$ for a vector with $d$ coordinates. The index $i$ identifies one coordinate. The double bars $\lVert x\rVert$ mean length and single bars around a number mean absolute value. For a real scale factor $c$, a norm satisfies

```math
\begin{aligned}
\lVert x\rVert &\geq 0, \qquad \lVert x\rVert=0 \iff x=0,\\
\lVert cx\rVert &= |c|\lVert x\rVert,\\
\lVert x+y\rVert &\leq \lVert x\rVert+\lVert y\rVert.
\end{aligned}
```

The zero vector has only zero entries. Reversing direction preserves length because $|-1|=1$. The last line is the triangle inequality. A direct move cannot cost more than going via a third point.

The induced distance $D(x,y)=\lVert x-y\rVert$ is nonnegative and zero exactly when $x=y$. Reversing the difference proves symmetry. Writing $x-y=(x-z)+(z-y)$ gives $D(x,y)\le D(x,z)+D(z,y)$. These four properties define a metric. Some metrics work directly on objects like strings, where subtraction has no natural meaning.

### One family of geometries

For $1\le p<\infty$, put $\delta=x-y$ and choose the exponent $p$. The sum symbol adds one term per coordinate. Taking the $p$-th root restores the original scale after raising each magnitude to a power.

```math
D_p(x,y)=\lVert\delta\rVert_p
=\left(\sum_{i=1}^d|\delta_i|^p\right)^{1/p}.
```

With $x=(1,2,3)$ and $y=(4,0,6)$ the displacement is $(1-4,2-0,3-6)=(-3,2,-3)$. Its absolute components are $(3,2,3)$.

```math
\begin{aligned}
D_1 &=3+2+3=8,\\
D_2 &=\sqrt{3^2+2^2+3^2}=\sqrt{9+4+9}=\sqrt{22}\approx4.690416,\\
D_3 &=\sqrt[3]{27+8+27}=\sqrt[3]{62}\approx3.957892,\\
D_\infty &=\max(3,2,3)=3.
\end{aligned}
```

Why the maximum? Let $m$ be the largest absolute component. At least one term in the sum is $m^p$ and each of the $d$ terms is at most $m^p$. Taking roots gives $m\le\lVert\delta\rVert_p\le d^{1/p}m$. As $p$ grows without bound, $d^{1/p}$ approaches 1. Both bounds meet at $m$.

This also proves $D_\infty\le D_2$. For the other side, write $a_i=|\delta_i|$. Expanding the square gives

```math
D_1^2=\left(\sum_i a_i\right)^2
=\sum_i a_i^2+2\sum_{i<j}a_i a_j\geq\sum_i a_i^2=D_2^2.
```

The second sum covers distinct pairs, all nonnegative. Taking square roots proves $D_\infty\le D_2\le D_1$ for **the same displacement**. Comparing different displacements can reverse their order. A has L1 of 10 and L2 of 10. B has L1 of 11 and L2 of $\sqrt{64+9}=\sqrt{73}<10$. E wins under the maximum because both changes have magnitude 7.

For $p=1/2$ the expression gives length 4 for $(1,1)$ while $(1,0)$ and $(0,1)$ each have length 1. Since $4>1+1$, the implementation rejects orders below 1.

### Direction, magnitude and the dot product

The dot product $x^\top y$ multiplies corresponding entries and sums them. The superscript $\top$ transposes a column. For two nonzero vectors the angle between them is $\theta$. Dividing by both lengths removes their scale.

```math
x^\top y=\sum_i x_i y_i=\lVert x\rVert_2\lVert y\rVert_2\cos\theta,
\qquad
s(x,y)=\frac{x^\top y}{\lVert x\rVert_2\lVert y\rVert_2},
\qquad
D_c(x,y)=1-s(x,y).
```

The similarity $s$ runs from -1 for opposite directions through 0 for perpendicular directions to 1 for the same direction. The dissimilarity $D_c$ runs from 0 to 2. A zero vector has no direction. The lab raises an explicit error for this case.

The query $q=(30,40)$ has length $\sqrt{900+1600}=50$. C has length 100. Their dot product is $30(60)+40(80)=1800+3200=5000$. Therefore $s(q,C)=5000/(50\cdot100)=1$, even though $D_2(q,C)=50$. F gives $30(80)+40(70)=2400+2800=5200$. Its larger magnitude lets it outrank C under raw dot product.

Two further checks isolate scale. Multiplying $(3,4)$ by four preserves cosine 1 and leaves a difference of $(9,12)$ with length 15. The short vectors $(0.1,0)$ and $(0,0.1)$ have dot product zero but are only $\sqrt{0.02}\approx0.141421$ apart.

**Cosine distance can violate the metric rules.** C and the query are distinct with zero cosine distance. Even on unit directions the triangle inequality can fail. For directions $(1,0)$, $(1,1)$ and $(0,1)$, the direct dissimilarity is 1. The two legs sum to $2(1-1/\sqrt 2)\approx0.5858$. A search method that needs the triangle inequality cannot assume it holds here.

For unit vectors $u=x/\lVert x\rVert_2$ and $v=y/\lVert y\rVert_2$, expand the square.

```math
\lVert u-v\rVert_2^2
=(u-v)^\top(u-v)=u^\top u+v^\top v-2u^\top v
=2-2s(x,y)=2D_c(x,y).
```

Consequently, ascending L2, ascending cosine distance and descending dot product give the same ranking on normalized inputs in exact arithmetic. The values still have different units and ranges. A cosine similarity cutoff of 0.9 corresponds to a unit-vector L2 radius of $\sqrt{2(1-0.9)}\approx0.4472$. Near ties can be sensitive to rounding.

### Mahalanobis distance and correlated counters

Higher traffic often increases both counters. A joint rise can be routine, whereas a rise in one and a drop in the other can signal a changed failure mode. We estimate the usual spread from a small, separate baseline. Its mean is $(30,40)$. Subtract that mean from each row.

| Original | Centered | Product of centered entries |
| --- | --- | ---: |
| (26, 38) | (-4, -2) | 8 |
| (28, 36) | (-2, -4) | 8 |
| (32, 44) | (2, 4) | 8 |
| (34, 42) | (4, 2) | 8 |

Let $X$ hold the four centered rows and let $n=4$. Both column sums of squares are $16+4+4+16=40$ and their cross-product sum is 32. As in the PCA lab, the sample covariance $S$ divides by $n-1=3$ after estimating the mean.

```math
S=\frac{X^\top X}{n-1}=\frac13\begin{bmatrix}40&32\\32&40\end{bmatrix},
\qquad
S^{-1}=\frac{3}{40^2-32^2}\begin{bmatrix}40&-32\\-32&40\end{bmatrix}
=\frac1{24}\begin{bmatrix}5&-4\\-4&5\end{bmatrix}.
```

For displacement $\delta=(a,b)$, the quadratic form weights each principal direction by its inverse variance.

```math
D_M^2=\delta^\top S^{-1}\delta
=\frac{a(5a-4b)+b(-4a+5b)}{24}
=\frac{5a^2-8ab+5b^2}{24}.
```

- D moves by $(8,8)$. The numerator is $320-512+320=128$. The distance is $\sqrt{128/24}=2.3094$.
- B moves by $(8,3)$. The numerator is $320-192+45=173$. The distance is $\sqrt{173/24}=2.6848$.
- Flipping the second sign in D gives $(8,-8)$, an equally long Euclidean move. Its numerator becomes $320+512+320=1152$, so its distance rises to $\sqrt{48}=6.9282$.

Multiplying $S$ by the directions $(1,1)$ and $(1,-1)$ gives scale factors $(40+32)/3=24$ and $(40-32)/3=8/3$. The first direction has nine times the variance. Moving the same length along it costs one third as much.

The inverse above is for hand calculation. The implementation factors $S=LL^\top$ once, with $L$ lower triangular. Solving $Lz=\delta$ gives coordinates in which the covariance is the identity. This is **whitening**. Since $S^{-1}=L^{-\top}L^{-1}$, the distance becomes $\sqrt{z^\top z}=\lVert z\rVert_2$. A positive definite covariance gives a real, positive diagonal. A constant or perfectly redundant feature can break this condition. The lab rejects unusable matrices.

### Sets and strings

For two tag sets $A$ and $B$, intersection $\cap$ retains shared entries, union $\cup$ retains all distinct entries and bars count members. Jaccard similarity is $J=|A\cap B|/|A\cup B|$. The corresponding distance is $1-J$.

- One incident has `cache, retry, timeout`. The other has `retry, timeout, queue, worker`.
- Two tags match. The union has $3+4-2=5$ elements, so $J=2/5=0.4$ and the distance is 0.6. Repetition and ordering are lost. Two empty sets receive similarity 1 by convention here.

For a string, order matters. Levenshtein distance counts the fewest single-character insertions, deletions and substitutions. Let $E(i,j)$ be the cost to turn the first $i$ characters of the source into the first $j$ characters of the target. Empty prefixes require $E(i,0)=i$ deletions or $E(0,j)=j$ insertions. For nonempty prefixes, the final operation must come from one of three states.

```math
E(i,j)=\min\left\{
\begin{aligned}
&E(i-1,j)+1 &&\text{delete}\\
&E(i,j-1)+1 &&\text{insert}\\
&E(i-1,j-1)+[x_i\ne y_j] &&\text{copy or replace}
\end{aligned}\right.
```

The bracket contributes 1 for a mismatch and 0 for a match. In `cache` to `caches`, the first five letters already match. One insertion suffices, and the length difference proves zero edits cannot suffice. The algorithm counts Unicode code points. A user-perceived character can contain several code points.

### Distributions and physical units

Use probability masses $p_i$ and $q_i$ for corresponding bins of distributions $P$ and $Q$. Each row must be nonnegative and sum to 1. **KL divergence** measures the extra expected log loss when $P$ generates the data and $Q$ supplies predicted probabilities. Subtract the ideal cost $-\ln p_i$ from $-\ln q_i$ and average under $P$.

```math
D_{\mathrm{KL}}(P\Vert Q)=\sum_{i:p_i>0}p_i(\ln p_i-\ln q_i).
```

Natural logs give nats. A bin with $p_i=0$ contributes zero. If $p_i>0$ and $q_i=0$, the cost is infinite. For $P=(0.9,0.1)$ and $Q=(0.5,0.5)$, direction matters.

```math
\begin{aligned}
D_{\mathrm{KL}}(P\Vert Q)&=0.9\ln(1.8)+0.1\ln(0.2)\approx0.368064,\\
D_{\mathrm{KL}}(Q\Vert P)&=0.5\ln(5/9)+0.5\ln(5)\approx0.510826.
\end{aligned}
```

A symmetric metric cannot behave like that. Cross-entropy equals the entropy of $P$ plus this forward divergence.

For latency histograms, *how far* the mass moves matters. Let $t_1<\cdots<t_b$ be the locations of $b$ ordered bins. The cumulative distribution function $F_P(t_i)$ totals the mass up to and including bin $i$. A positive cumulative gap is surplus mass on the left and a negative gap is a deficit. At least the absolute gap must cross the next interval. Moving it along the line achieves this lower bound. Summing work gives the one-dimensional Wasserstein distance.

```math
W_1(P,Q)=\sum_{i=1}^{b-1}|F_P(t_i)-F_Q(t_i)|(t_{i+1}-t_i).
```

| Distribution | Mass by bin | Cumulative mass | Absolute gaps to late |
| --- | --- | --- | --- |
| Early | (0.5, 0.5, 0, 0) | (0.5, 1, 1, 1) | (0.5, 1, 0.5, 0) |
| Uniform | (0.25, 0.25, 0.25, 0.25) | (0.25, 0.5, 0.75, 1) | (0.25, 0.5, 0.25, 0) |
| Late | (0, 0, 0.5, 0.5) | (0, 0, 0.5, 1) | (0, 0, 0, 0) |

The final gap is zero. For unit spacing, early to late costs $0.5+1+0.5=2$ bins. Uniform to late costs $0.25+0.5+0.25=1$ bin because half the mass is already in the last two bins. At positions $(0,10,20,30)$ milliseconds the first cost is $5+10+5=20$ ms. Forward KL is infinite for the disjoint pair. Category IDs with arbitrary order have no such transport interpretation.

### From errors to weight penalties

Let $e_i$ be prediction minus target for observation $i$. With three errors $(1,-1,4)$, mean absolute error is $\lVert e\rVert_1/3=(1+1+4)/3=2$. Mean squared error is $\lVert e\rVert_2^2/3=(1+1+16)/3=6$. The largest error contributes 16 of 18 squared units. MAE stays in the target units. MSE has squared units and is more sensitive to large residuals. Squared distance preserves ranking but can violate the triangle inequality.

A **regularizer** charges for the size of the weights $w$. Consider two independent coordinates, an identity design matrix and desired coefficients $z=(3,0.5)$. The fit term is $\tfrac12\lVert w-z\rVert_2^2$. Let $\lambda\ge0$ control the penalty. The factor one half cancels the 2 when differentiating a square.

1. Add $\lambda\lVert w\rVert_1$. In a single coordinate $t$ with target $a$, the derivative is $t-a+\lambda$ on the positive side and $t-a-\lambda$ on the negative side. The first gives $t=a-\lambda$ if $a>\lambda$. The second gives $t=a+\lambda$ if $a<-\lambda$. For $|a|\le\lambda$, the left slope at zero is nonpositive and the right slope is nonnegative. The minimum is zero. This is **soft thresholding**.
2. Add $\tfrac{\lambda}{2}\lVert w\rVert_2^2$. The derivative is $t-a+\lambda t$. At the minimum $(1+\lambda)t=a$, giving $t=a/(1+\lambda)$.

At $\lambda=1$, L1 gives $(3-1,0)=(2,0)$. Squared L2 gives $(3/2,0.5/2)=(1.5,0.25)$. The corner of L1 can set a coefficient exactly to zero. Squared L2 shrinks continuously. Elastic Net uses both penalties. These coordinate formulas rely on the identity design. General regression needs the design matrix as well.

## 5. Visualization

Imagine increasing a radius from zero around the dark square. Each point of the teal boundary has the same distance to the query in that panel. The first record it touches wins. A unit ball uses radius one. These panels use the winning radius and identical axis scales.

![A diamond reaches A, a circle reaches B, a square reaches E and the tilted ellipse reaches D.](outputs/neighbors.png)

For the weight problem the center of the dashed fit circle is $z$. The solid contour passes through the optimum at that penalty value. Its corner lies on an axis in the first panel. Each panel has its own penalty level.

![Fit contours meet the L1 diamond at a zero second weight and the squared L2 circle at a nonzero second weight.](outputs/regularization.png)

## 6. Build from scratch

The core files use the standard library. Start with the loop below for moderate finite coordinates. With the lab on the import path, it reproduces B's displacement and distance.

```python
import math

def euclidean(query: tuple[float, ...], row: tuple[float, ...]) -> float:
    total = 0.0
    for left, right in zip(query, row, strict=True):
        delta = right - left
        total += delta * delta
    return math.sqrt(total)

print(euclidean((30.0, 40.0), (38.0, 43.0)))
```

The first pass accumulates 64 and the second adds 9. The final square root gives 8.54400374531753. The general implementation separates validation, subtraction, norm and selection so each can be tested independently.

```python
from distances import distance, top_k, unit, dot
from main import ARCHIVE, QUERY

print(top_k(QUERY, ARCHIVE, distance, 2))
directions = {key: unit(row) for key, row in ARCHIVE.items()}
print(top_k(unit(QUERY), directions, dot, 2, maximize=True))
```

The first call ranks the raw counts. The second ranks directions. Normalizing the corpus once lets the scoring function use a dot product per row.

### Approximate tag overlap with MinHash

For a shared random ordering of the tag universe, store the smallest rank in each set. The minima match exactly when the first member of the union lies in the intersection. Every union member is equally likely to come first. For the tag example, two of five possible first members produce a match. The probability is exactly $J=2/5$.

The shared order `retry, worker, queue, cache, timeout` gives both sets first rank 0. Swapping the first two tags gives first ranks 1 and 0. Comparing ranks from independent orderings for the two sets would break this argument.

For $k$ independent permutations, let $I_j$ equal 1 on a match and 0 otherwise. Estimate $J$ by $\widehat J=(I_1+\cdots+I_k)/k$. Each indicator has mean $J$ and variance $J(1-J)$ because $I_j^2=I_j$. The variance of the sum is $kJ(1-J)$. Dividing by $k^2$ and taking a square root gives a standard error of $\sqrt{J(1-J)/k}$. Going from 50 to 200 permutations should halve that scale. An individual pair can still get worse.

[minhash.py](minhash.py) creates 100 synthetic sets using overlapping tag pools and extra background tags. It makes 200 shared permutations, then uses prefixes of lengths 50, 100 and 200. Each signature pair is compared against exact Jaccard. There are $100\cdot99/2=4950$ unordered pairs. The runs share prefixes and the pairs share sets, so the errors are correlated. The dashed curve is the square root of mean predicted squared error over these pairs.

![Measured MAE and RMSE fall with longer signatures in this run.](outputs/minhash-error.png)

## 7. Code explanation

- [distances.py](distances.py) uses immutable tuples and a callable `Score`. In Java a matching interface could be `ToDoubleBiFunction<double[], double[]>`. Python can pass a function, a lambda, or an instance implementing `__call__`. Type hints alone do not enforce array shapes at runtime. `zip(..., strict=True)` rejects mismatches that plain `zip` would silently truncate.
- The general norm divides by the largest magnitude $m$, computes powers of numbers in $[0,1]$, then multiplies the answer by $m$. For $m=0$ it returns zero immediately. `math.hypot` handles L2 and `math.fsum` reduces summation error. Direct squaring of a representable value like `1e200` would already overflow a double. Some final results and raw products can still exceed the float range.
- `unit` scales before dividing by length. `cosine_distance` evaluates half the squared distance between two unit vectors. This avoids subtracting a rounded cosine close to one from one. This is the same cancellation issue as in [Numerical Stability](../13-numerical-stability/README.md).
- `Mahalanobis` stores the lower triangle. At row $i$ subtract the already known products $L_{ij}z_j$ for $j<i$ from $\delta_i$, then divide by $L_{ii}$. This forward substitution reuses the factor across searches. The diagonal check also rejects numerically unresolved pivots.
- `top_k` streams eligible candidates into `heapq.nsmallest`. A tuple key uses the signed score first and ID second. Only the key changes sign for maximum similarity. The caller receives the original scores. Rejecting nonfinite values prevents unstable ordering.
- [comparisons.py](comparisons.py) keeps two edit rows and uses the shorter string as the table width. The transport loop carries a signed cumulative balance. Taking the absolute value before adding the next signed difference would lose cancellations.
- [minhash.py](minhash.py) uses a rank beyond the last valid rank for empty sets. A signature is meaningful only with its original universe and permutation family. The lab generates every compared signature in the same call.

Let $n$ be the archive size, $d$ the dimension, $k$ the result count, $a,b$ string lengths, $h$ the number of permutations, $U$ the tag vocabulary size and $T$ the total number of tag memberships. Space excludes original inputs.

| Operation | Time | Extra space in this implementation |
| --- | --- | --- |
| One Lp, dot or cosine score | $O(d)$ | $O(d)$ for checked vectors |
| Exact scan and selection with linear scores | $O(nd+n\log k)$ | $O(d+k)$ |
| Covariance from $r$ calibration rows and factorization | $O(rd^2+d^3)$ | $O(rd+d^2)$ |
| One Mahalanobis score after factorization | $O(d^2)$ | $O(d)$ beyond the stored factor |
| Edit comparison | $O(ab)$ for nonempty strings | $O(\min(a,b)+1)$ |
| KL or W1 with aligned bins | $O(b)$ for $b$ bins | $O(b)$ |
| Build signatures for $n$ sets | $O(U\log U+h(U+T+n))$ | $O(U+hn)$ |
| Compare two signatures | $O(h)$ | $O(1)$ |

The all-pairs experiment additionally stores a quadratic number of pair results. Direct set intersection is often simpler and faster for small sets. MinHash helps when fixed-size comparisons or candidate filtering justify the preprocessing cost.

## 8. Execution

Run from the learning project root in Windows PowerShell. The `-S` checks run without site packages. The library comparisons and plot generation use the existing environment described in [requirements.txt](requirements.txt).

```powershell
$lab = '.\01-math-foundations\14-norms-and-distances'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S "$lab\minhash.py"
& $python -B -S -m unittest discover -s $lab
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m unittest discover -s $lab -v
```

### Incident search and worked cases

```text
Incident search | (retries, timeouts) | query (30.0, 40.0)
ID       L1       L2     Linf   1-cosine   Mahalanobis     dot
A     10.00   10.000    10.00   0.010051       4.5644    2800
B     11.00    8.544     8.00   0.003218       2.6848    2860
C     70.00   50.000    40.00   0.000000      10.9924    5000
D     16.00   11.314     8.00   0.000342       2.3094    3060
E     14.00    9.899     7.00   0.019731       6.0622    2430
F     80.00   58.310    50.00   0.021650      14.4338    5200
L1           top 3: A B E
L2           top 3: B E A
Linf         top 3: E B D
Cosine       top 3: C D B
Mahalanobis  top 3: D B A
Dot          top 3: F C D
Unit vectors | cosine, L2 and dot: C D B A E F
Reference pair | L1, L2, L3, Linf: (8.0, 4.690416, 3.957892, 3.0)
(3.0, 4.0) vs (12.0, 16.0): cosine=1.000000  L2=15.000000
(0.1, 0.0) vs (0.0, 0.1): cosine=0.000000  L2=0.141421
Tags | Jaccard=0.400
Edits | cache -> caches: 1
KL | forward=0.368064  reverse=0.510826 nats
Disjoint | KL=inf  W1=2 bins
Uniform to late | W1=1 bin
Disjoint | W1=20 ms
Errors (1.0, -1.0, 4.0) | MAE=2.00  MSE=6.00
Penalty demo | L1=(2.0, 0.0)  squared L2=(1.5, 0.25)
```

The columns have different meanings. Compare records within a column. No common threshold applies across columns. Inspecting the top three helps catch the tie at maximum distance 8 for B and D.

### Approximation study

```text
MinHash | 100 sets | 4950 distinct pairs | shared prefixes
Permutations      MAE     RMSE    sqrt(expected MSE)
          50  0.03234  0.04234     0.04507
         100  0.02459  0.03229     0.03187
         200  0.01718  0.02239     0.02253
```

MAE averages the absolute difference between estimated and exact Jaccard. RMSE takes the square root after averaging squared errors. Four times as many permutations cut observed RMSE from 0.04234 to 0.02239 in this run. The result depends on the data and the random ordering.

All 52 distinct [geometry and retrieval](tests/test_distances.py) and [comparison and approximation](tests/test_comparisons.py) tests passed with and without site packages. These include tiny probability masses, extreme scales, degenerate covariance, near-parallel vectors, invalid shapes, ties, duplicate observations, empty inputs and a complete enumeration of a tiny permutation space. The [figure generator](figures.py) rebuilds all three plots. No network calls are needed for these experiments.

## 9. Production approach

[compare.py](compare.py) runs independent CPU calculations. Its retrieval example uses eight random prototype vectors, noisy group members and 32 separate queries. The corpus vectors receive independent positive length multipliers. The relevance rule is shared group membership.

```text
640 Lp comparisons | max gap=1.78e-15 | 128 cosine checks passed
70 Mahalanobis checks | max gap=4.44e-15
SciPy agreement | 4950 Jaccard pairs, 50 KL and 50 uneven-grid W1 cases
Identity design | Lasso and Ridge coefficients agree
Synthetic retrieval | 64 items, 32 separate queries, 64 dimensions, 8 groups
Same group at rank one | L2=32/32  dot=30/32  cosine=32/32
Normalized top-five order | L2, dot, cosine and NumPy agree on 32/32 queries
```

Matching the top group and reproducing the whole top-five order measure different things. The latter checks the unit-vector identity against a vectorized matrix product. The former depends on synthetic labels. Neither result establishes search quality for a real embedding model.

- [NumPy norms](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) use `axis=1` for one norm per row. Without a row axis, a matrix may yield a single answer. A batched unit-vector dot product can use matrix multiplication. Chunk large batches to bound the query-by-corpus score matrix.
- [SciPy cosine](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html) reports a dissimilarity. [SciPy Mahalanobis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.mahalanobis.html) accepts inverse covariance. Only the comparison adapter computes that inverse. In production, fit the transform on representative training data, check conditioning, consider shrinkage when necessary, then version the transform with the index. Prewhitened points allow ordinary L2 search.
- [SciPy Wasserstein](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html) accepts positions and weights separately. Passing probabilities as positions silently changes the problem. The lab checks unevenly spaced bins too.
- [Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html) divides the squared residual by $2n$. Multiplying its objective by $n=2$ yields our half-squared fit term and an L1 strength of $2\alpha$. Use $\alpha=0.5$. [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) uses the full squared residual. Multiplying our squared L2 objective by two gives its convention with $\alpha=1$. Both comparisons disable the intercept.
- Start with exact retrieval. KD trees split along coordinates and ball trees use nested regions. Their pruning benefit depends on dimension and geometry. Approximate nearest neighbor search trades possible misses for lower search cost. HNSW navigates a layered graph, IVF narrows search to selected partitions, product quantization compresses vector blocks and locality-sensitive hashing groups likely matches. Benchmark recall at $k$ against exact IDs, latency percentiles and memory at the same settings. Check index support for the scoring rule.

## 10. Real-world applications

For a Java incident service, a capacity lookup could keep raw magnitudes while a pattern lookup could use directions. Persist the feature order, interval length, preprocessing version, score name and sorting direction. Reject an unknown model version or dimension. Decide separately how to handle all-zero windows. A successful numerical comparison cannot settle whether a candidate helped resolve an incident.

Similar choices appear in embedding retrieval, recommender ranking, tag deduplication, typo matching and latency drift. A loss evaluates a prediction. A penalty constrains weights. Huber loss combines a smooth quadratic region with a linear tail. A margin loss can charge only for violating a required gap. These are motivations for later lessons.

The [course page](https://aiengineeringfromscratch.com/learn/math-foundations/norms-and-distances) and [pinned reference lesson](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances) cover the scoring families. The [English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances/docs/en.md), [Python example](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances/code/distances.py), [TypeScript example](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances/code/distances.ts) and [selection prompt](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances/outputs/prompt-distance-chooser.md) informed this lab. Different random generators in the two source demos produce different candidate sets. The fixed archive here isolates the scoring choice. We also use an explicit zero-direction policy and compute the regularized optimum with a fit term.

[Previous · Numerical Stability](../13-numerical-stability/README.md) · [Next · Statistics for ML](../15-statistics-for-ml/README.md)
