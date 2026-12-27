# 21 · Graph Theory for ML

[Roadmap](../../ROADMAP.md#phase-01) · [Demo](main.py) · [Algorithm guide](outputs/graph-analysis.md) · [Library checks](compare.py)

## 1. The problem

A service routes a request from relay 0 to relay 5. It chooses a path with the fewest links and reports a cost of 18 ms. A path with two extra links costs only 7 ms. The topology is correct. The routing objective is wrong.

The same six relays raise two other questions. Which link separates the network into two groups if it fails? How far can a measurement at relay 0 influence the other relays after two rounds of local updates?

![Two routes across the same graph with transit times on each edge](outputs/routes.png)

The times are synthetic, additive and fixed. The links in this example work in both directions. A production service call graph may have one-way dependencies, parallel work, retries and costs that change over time.

## 2. The concept

A graph $G=(V,E)$ consists of a set $V$ of vertices, also called nodes, and a set $E$ of edges joining them. Let $n=|V|$ count nodes and $m=|E|$ count edges. A node feature describes an entity. An edge describes a relationship. An edge weight gives that relationship a numerical interpretation.

| Modeling choice | Meaning | Example |
|---|---|---|
| Undirected | Either endpoint can reach the other over this edge | Relay link |
| Directed | An arrow goes from a source to a target | Page link |
| Unit weight | Every edge counts as one hop | Reachability |
| Cost | Lower is preferable | Transit time in ms |
| Affinity | Higher means stronger interaction | Interaction count |

A path is a sequence of adjacent nodes without repetition. A walk can return to a node. A cycle returns to its start after visiting distinct intermediate nodes. The relays form two triangles, each a three-node clique with every pair connected. The single edge between 2 and 3 is a bridge. Removing it increases the number of connected components.

**Keep costs and affinities separate.** The routing experiment uses time in milliseconds. The structure and feature experiments use unit weights. A slow 9 ms link should not automatically get nine times the influence of a 1 ms link.

### Two views of the same edges

An adjacency list stores each node's neighbors. This is the order in which the [demo](main.py) inserts them. Integer IDs give the matrix row order.

```text
0   [2, 1]
1   [0, 2]
2   [0, 3, 1]
3   [2, 5, 4]
4   [3, 5]
5   [3, 4]
```

The adjacency matrix $A$ has one row and column per node. Entry $A_{ij}$ holds the weight of edge $i\to j$ or zero if absent. Undirected edges produce symmetric entries. This implementation stores outgoing adjacency in a dictionary per node and generates dense views on request.

Degree counts neighbors. Strength sums their weights. Node 2 has three neighbors. With time costs its strength is $9+1+2=12$ ms. With unit edges the sum is 3. The six degrees add to $2+2+3+3+2+2=14=2m$ because both endpoints count each undirected edge. A directed graph counts incoming and outgoing links separately.

## 3. Under the hood

### Breadth-first search

BFS uses a first-in, first-out queue. Mark each node when enqueuing it and store the parent that first reached it. A node's first distance is its minimum hop count because the queue finishes each distance layer before advancing beyond it.

| Removed | Newly discovered | Remaining queue |
|---|---|---|
| 0 | 2, 1 | 2, 1 |
| 2 | 3 | 1, 3 |
| 1 | none | 3 |
| 3 | 5, 4 | 5, 4 |
| 5 | none | 4 |
| 4 | none | empty |

The parents give $5\leftarrow3\leftarrow2\leftarrow0$. Reverse this chain to get the route. Its cost is $9+1+8=18$ ms. With the bridge removed, a search from 0 reaches only 0, 1 and 2. Starting another BFS at the next unseen node discovers the other component.

### Depth-first search

DFS stores the unfinished neighbor iterators on a last-in, first-out stack. Start at 0, descend through 2, 3 and 5, then reach 4. Both neighbors of 4 have already been seen. Return through the stack to 2 and continue with 1. The discovery order is $0,2,3,5,4,1$. The order includes backtracking and is not itself a route. Neighbor insertion order can change both traversal orders. Minimum hop counts remain the same.

### Minimum total cost

Dijkstra's algorithm prioritizes the lowest known total cost. A **relaxation** replaces a tentative distance and parent when an alternative route is cheaper. Let $d[u]$ be the current cost to node $u$, and $w_{uv}$ the cost of the next link. The candidate is $d[u]+w_{uv}$.

| Settled node | Cost | Updated destinations |
|---|---:|---|
| 0 | 0 | 2 at 9, 1 at 1 |
| 1 | 1 | 2 at $1+2=3$ |
| 2 | 3 | 3 at $3+1=4$ |
| 3 | 4 | 5 at $4+8=12$, 4 at $4+2=6$ |
| 4 | 6 | 5 at $6+1=7$ |
| 5 | 7 | none |

The heap can hold old prices for 2 and 5. Skip an entry if its price no longer matches the distance table. With nonnegative costs, a future detour cannot reduce a settled minimum. The graph class uses strictly positive weights so that zero can consistently represent an absent edge in its matrices.

## 4. Mathematics

### Degrees and the Laplacian

Let $d_i=\sum_j A_{ij}$ be the strength at node $i$. The degree matrix $D$ puts $d_i$ at diagonal position $i$ and zero elsewhere. The unnormalized graph Laplacian is $L=D-A$.

![Rows of adjacency, degree and Laplacian with node 2 outlined](outputs/matrices.png)

Reading the outlined row from left to right gives

```math
\begin{aligned}
A_{2,:}&=[1,1,0,1,0,0],\\
D_{2,:}&=[0,0,3,0,0,0],\\
L_{2,:}&=[-1,-1,3,-1,0,0].
\end{aligned}
```

For a column $x$ with one real value per node, $(Lx)_i=d_ix_i-\sum_j A_{ij}x_j=\sum_j A_{ij}(x_i-x_j)$. Each term compares the node to a neighbor. At node 2 the result is $3x_2-x_0-x_1-x_3$. The row sums to zero, so a constant signal gives zero.

### Why zeros count components

For nonnegative symmetric edges, multiply the last expression by $x_i$ and sum over all nodes. An undirected edge contributes once from each end. Writing its weight as $w$ gives

```math
w x_i(x_i-x_j)+w x_j(x_j-x_i)=w(x_i^2-2x_ix_j+x_j^2)=w(x_i-x_j)^2.
```

Therefore, counting each undirected edge once,

```math
x^T L x=\sum_{\{i,j\}\in E}w_{ij}(x_i-x_j)^2\ge0.
```

Here $x^T$ is the transpose. The scalar on the left measures variation across edges. Nonnegative energy for every $x$ makes $L$ positive semidefinite. For a nonzero eigenvector $v$ satisfying $Lv=\lambda v$, the energy equals $\lambda v^Tv$. Since $v^Tv>0$, every eigenvalue $\lambda$ is nonnegative.

Energy zero requires equality across every positive edge. Following a path forces that same value throughout its connected component. Different components can each choose their own constant. There is one independent zero direction per component, including isolated vertices.

Take $x=[1,1,1,-1,-1,-1]^T$. The six internal edges contribute zero. The bridge contributes $(1-(-1))^2=4$. Remove it and the energy falls to zero. The two triangles can now vary independently. Use traversal for the exact answer when numerical precision makes a very weak link look like zero.

### Spectral clustering

Sort the eigenvalues as $\lambda_1\le\lambda_2\le\cdots\le\lambda_n$. For a connected undirected graph, the constant direction has $\lambda_1=0$. Among unit vectors perpendicular to it, a vector for $\lambda_2$ minimizes variation. To see this, expand the vector in the orthonormal eigenbasis. Its energy is a weighted average of the remaining eigenvalues with squared coordinates as weights. The minimum is $\lambda_2$.

This second eigenvalue is the **algebraic connectivity**. A corresponding direction is a **Fiedler vector**. Its signs give a candidate two-way split. Exchanging every sign leaves the partition unchanged. Repeated eigenvalues can make the choice of direction nonunique. A sign cut is a heuristic for a discrete partition.

For this graph the two triangles are mirror images. Look for a direction $v=(a,a,b,-b,-a,-a)^T$. Comparing row 0 and row 2 of $Lv=\lambda v$ gives

```math
\begin{aligned}
2a-a-b&=\lambda a \quad\Longrightarrow\quad b=(1-\lambda)a,\\
3b-a-a-(-b)&=\lambda b \quad\Longrightarrow\quad (4-\lambda)b=2a.
\end{aligned}
```

Substitute the first result into the second and cancel $a\ne0$. Then $(4-\lambda)(1-\lambda)=2$, giving $\lambda^2-5\lambda+2=0$. The smaller root is $(5-\sqrt{17})/2\approx0.438447$. The computed full spectrum confirms this is the second eigenvalue. The remaining shape parameters follow from $b/a=1-\lambda$ and $4a^2+2b^2=1$.

The [previous Fourier lab](../20-fourier-transform/README.md) used a basis of regular oscillations. Here the eigenvectors of $L$ give a basis adapted to connectivity. A low eigenvalue means little variation across strong edges. Nodes need no clock or natural one-dimensional order.

### Message passing

Let $H$ have shape $n\times f$, with one row per node and $f$ input features. A shared matrix $W$ of shape $f\times g$ produces $g$ output features. A simple layer first averages neighbors, then applies the same linear map at every node.

```math
P_{ij}=\frac{A_{ij}}{d_i},\qquad
H^{(t+1)}=P H^{(t)}W.
```

The superscript $t$ counts rounds. Define an isolated row of $P$ as zero. Every nonempty row sums to one. All destinations read the same old feature matrix before any new row is used.

Start with $H^{(0)}=[6,0,0,0,0,0]^T$ and scalar weight 1. Node 1 averages nodes 0 and 2, giving $(6+0)/2=3$. Node 2 averages 0, 1 and 3, giving $(6+0+0)/3=2$. Node 3 still reads the original zero at node 2. The next round gives node 3 a value of $(2+0+0)/3=2/3$. Node 0 now receives $(3+2)/2=2.5$.

With two different maps, take $W_1=[1,2]$ and $W_2=[1,0.5]^T$. Node 2's first output is $[2,4]$. Node 3 averages that with two zero vectors, producing $[2/3,4/3]$. Multiplying by $W_2$ yields $2/3+(4/3)(0.5)=4/3$. These are fixed weights with identity activation. No parameters are trained.

Without self messages, two applications follow walks of exactly two edges. On a three-node chain, a two-step walk from the first node can return to itself or reach the third node. It cannot finish at the middle node. Adding self-links allows shorter walks to contribute.

A common GCN variant uses $\hat A=A+I$ to include each node's own features. Here $I$ is the identity matrix and $\hat D$ contains the new row sums. The symmetric mixing matrix is $\hat D^{-1/2}\hat A\hat D^{-1/2}$. Each link is divided by the square root of the product of its endpoint strengths. Node 2 receives $6/\sqrt{4\cdot3}=\sqrt3$ from node 0. This normalization generally has nonunit row sums.

### PageRank

A separate directed example uses four pages with links $0\to1$, $0\to2$, $1\to2$, $2\to0$, $2\to3$. Page 3 has no outgoing links. Start with equal scores $1/4$. At each step, distribute a fraction $\alpha=0.85$ of each score across outgoing links in proportion to their weights. Redistribute a dangling page's share uniformly and spread the remaining restart mass uniformly.

For node $v$, write $r_u$ for the old score of source $u$, $s_u$ for its outgoing strength and $b$ for the sum of old scores at dangling nodes.

```math
r'_v=\frac{1-\alpha+\alpha b}{n}+\alpha\sum_{u\to v}r_u\frac{w_{uv}}{s_u}.
```

On the first step the common base is $(0.15+0.85\cdot0.25)/4=0.090625$. Page 2 receives $0.85(0.25/2+0.25)=0.31875$ from pages 0 and 1. Its new score is $0.409375$. Repeat until the sum of absolute score changes falls below $10^{-12}$. The total remains one.

## 5. Visualization

![The sign split and algebraic connectivity as links are added](outputs/connectivity.png)

Node IDs 0 through 2 have positive coordinates. IDs 3 through 5 have negative ones. The two endpoints of the bridge are closer to zero than the other nodes. Starting from disconnected triangles, add the links $(2,3)$, $(0,5)$ and $(1,4)$ in order. The [measured connectivity](outputs/connectivity.csv) increases on each addition in this example.

![Feature values at the start and after each simultaneous update](outputs/messages.png)

The vertical scale is shared. The first nonzero value across the bridge appears in round two. These values are local averages. Their sum need not be conserved on an irregular graph. PageRank distributes a source's score among its destinations and conserves total score.

## 6. Build from scratch

The core uses the Python standard library. [graph.py](graph.py) owns edges, traversal, paths and ranking. [spectral.py](spectral.py) diagonalizes a small symmetric Laplacian and constructs a two-way split. [messages.py](messages.py) aggregates directly from sparse rows. [main.py](main.py) defines the examples.

```python
from graph import bfs, dijkstra
from main import network

routing = network(costs=True)
assert bfs(routing, 0).path_to(5) == [0, 2, 3, 5]
fastest = dijkstra(routing, 0)
assert fastest.distance[5] == 7
assert fastest.path_to(5) == [0, 1, 2, 3, 4, 5]
```

```python
from graph import components
from main import network
from messages import propagate
from spectral import bisect, modes, zero_count

g = network()
assert bisect(g) == ([0, 1, 2], [3, 4, 5])
assert zero_count(modes(network(0))) == len(components(network(0))) == 2
x = [[6.0], [0.0], [0.0], [0.0], [0.0], [0.0]]
one = propagate(g, x, [[1.0]])
two = propagate(g, one, [[1.0]])
assert one[3] == [0.0]
assert abs(two[3][0] - 2 / 3) < 1e-12
```

## 7. Code explanation

- `Graph.connect` checks both endpoints before mutation. It updates both dictionary rows for an undirected edge. Repeated insertion replaces the weight. Each row is independent. A read-only mapping view prevents callers from mutating just one direction.
- `deque.popleft()` is like removing from the front of a Java `ArrayDeque`. Python `list.pop(0)` would shift the remaining elements. The distance dictionary doubles as the BFS discovery set. Python dictionaries preserve insertion order. To reproduce the same order in Java, use ordered neighbors such as a `LinkedHashMap`.
- The DFS stack holds iterators. The loop's `else` runs when the top iterator finishes without a `break`. This preserves recursive discovery order while supporting a long chain without using the Python call stack.
- `heapq` maintains a min-heap of pairs. Cost is compared first and the node ID breaks ties. In Java a `PriorityQueue` with an explicit comparator can implement the same ordering.
- `modes` scales by the maximum degree, starts with identity eigenvectors and performs repeated sweeps of Jacobi rotations. Each step rotates coordinates $p,q$ to clear an off-diagonal entry. For diagonal values $a,b$ and cross term $z$, the new cross term is $z(c^2-s^2)+(a-b)cs$, where $c$ and $s$ are cosine and sine. Setting it to zero gives a quadratic in $t=s/c$. The implementation uses the smaller rotation, updates both symmetric entries and applies the same rotation to the accumulated eigenvectors. It rescales eigenvalues only after convergence.
- `zero_count` uses a relative threshold. The spectral split returns two existing components directly and rejects a request to arbitrarily merge more than two. If a connected graph looks disconnected at the chosen precision, it stops. A near-zero coordinate in a sign split is assigned to the first group. A weak link and a repeated eigenvalue both deserve inspection.
- `propagate` uses a fresh result to avoid order-dependent updates. Bad shapes and nonfinite features fail early. For directed graphs a caller must choose an incoming or outgoing aggregation convention before applying an appropriate algorithm. This lab limits feature mixing to undirected edges.

| Operation | Time | Space including outputs |
|---|---|---|
| Adjacency dictionaries | Expected $O(n+m)$ to build | $O(n+m)$ |
| Dense matrices | $O(n^2)$ per matrix | $O(n^2)$ |
| Out-degree / in-degree in this layout | $O(1)$ / $O(n)$ | $O(1)$ |
| BFS, DFS or components | $O(n+m)$ | $O(n)$ beyond the graph |
| Dijkstra with stale heap entries | $O((n+m)\log n)$ for this simple graph | $O(n+m)$ |
| PageRank for $r$ rounds | $O(r(n+m))$ | $O(n)$ beyond the graph |
| Dense rotations for $s$ sweeps | $O(sn^3)$ | $O(n^2)$ |
| One sparse propagation | $O((n+m)f+nfg)$ | $O(n+ng+fg+f+\Delta)$ beyond inputs |

Here $\Delta$ is the maximum neighbor count, $f$ the input width and $g$ the output width. The feature pass stores a transposed view of weights as tuples, one copied neighborhood and one aggregate at a time.

## 8. Execution

Use PowerShell from the project root. The first two commands after setup work without site packages. [Optional dependencies](requirements.txt) support comparisons and plots.

```powershell
$lab = '.\01-math-foundations\21-graph-theory'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

### Local demo

```text
BFS order [0, 2, 1, 3, 5, 4]
DFS order [0, 2, 3, 5, 4, 1]
Hop counts by node [0, 1, 1, 2, 3, 3]
BFS | [0, 2, 3, 5]  hops=3  cost=18 ms
Dijkstra | [0, 1, 2, 3, 4, 5]  hops=5  cost=7 ms
Degrees [2, 2, 3, 3, 2, 2]
Cross links=0  components=2  zero modes=2  lambda2=0.000000
Cross links=1  components=1  zero modes=1  lambda2=0.438447
Cross links=2  components=1  zero modes=1  lambda2=1.000000
Cross links=3  components=1  zero modes=1  lambda2=2.000000
Eigenvalues [0.0, 0.438447, 3.0, 3.0, 3.0, 4.561553]
Fiedler vector [0.464705, 0.464705, 0.260956, -0.260956, -0.464705, -0.464705]
Sign cut ([0, 1, 2], [3, 4, 5])
Round 0 [6.0, 0.0, 0.0, 0.0, 0.0, 0.0]
Round 1 [0.0, 3.0, 2.0, 0.0, 0.0, 0.0]
Round 2 [2.5, 1.0, 1.0, 0.666667, 0.0, 0.0]
Two linear maps | node 3=1.333333
Symmetric with self [2.0, 2.0, 1.732051, 0.0, 0.0, 0.0]
PageRank [0.233994, 0.186671, 0.345341, 0.233994]
Total score=1.000000
```

All 53 distinct [graph and routing](tests/test_graph.py) and [spectral and propagation](tests/test_learning.py) tests passed in both environments. They cover cycles, isolated nodes, a long chain, invalid endpoints, stale heap entries, dangling scores, weighted means, eigenpair residuals, tiny weights, nonconvergence, walk lengths and synchronous updates.

### Independent checks

```text
NetworkX | 60 random graphs  PageRank gap=2.965e-13
NumPy | 30 random undirected spectra  eigenvalue gap=4.263e-14
PyTorch CPU | 32 layer outputs  gap=1.998e-15
Feature order | 720 consistent relabelings
Club | nodes=34  edges=78
Degree counts {1: 1, 2: 11, 3: 6, 4: 6, 5: 3, 6: 2, 9: 1, 10: 1, 12: 1, 16: 1, 17: 1}
Unit | lambda2=0.468525  sizes=[15, 19]  agreement=32/34  gap=2.842e-14
Weighted | lambda2=1.187107  sizes=[16, 18]  agreement=33/34  gap=5.684e-14
```

The comparisons check each random graph from every source, the eigen-equation $LV=V\Lambda$ with eigenvector columns in $V$ and eigenvalues on the diagonal of $\Lambda$, orthonormality, rank scores and both normalization choices. The dense PyTorch operations use CPU float64.

## 9. Production approach

[NetworkX shortest paths](https://networkx.org/documentation/stable/reference/algorithms/shortest_paths.html) provide a useful baseline for a graph that fits in memory. [PageRank](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html) needs an explicit weight interpretation, damping, convergence rule and policy for nodes without outgoing links.

For a million nodes a dense float64 adjacency alone would require $10^{12}\times8$ bytes, about 8 TB before overhead. Store sparse edges for a sparse graph. For a few eigenpairs, consider a symmetric sparse solver such as [SciPy eigsh](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html). For simple connectivity, use traversal. The dense solver here is designed for small examples.

A Java service can send a graph snapshot as stable node IDs, an ordered feature schema, an edge list, direction, units and a version. Keep an explicit ID-to-row mapping across the Java and Python boundary. Include isolated nodes separately from edges. Test that relabeling the entire graph and reordering the feature rows consistently gives the same predictions after undoing the permutation. Validate that evaluation edges and future information are absent from training snapshots.

## 10. Real world applications

### A public network with known group labels

[NetworkX's club network](https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html) has 34 nodes and 78 edges. The degree histogram counts incident links independently of their strengths.

![Degree distribution in the club network](outputs/degrees.png)

[compare.py](compare.py) computes the sign cut first. Only then does it compare with the recorded groups, accepting either label orientation. A unit-edge model agrees on 32 of 34 nodes. Treating the recorded interaction counts as affinities changes the split and gives 33 of 34. This is one descriptive comparison on one network. It does not measure generalization to new graphs. Only aggregate results are saved.

### From relationships to features

A recommendation graph can connect users to items. A two-hop walk connects users who interacted with the same item. A knowledge graph can use directed typed links, so reversing an edge can change the meaning of a query. In a service dependency graph, traversal can identify potentially affected services, while observed traces are needed to establish the cause of an incident.

The [graph convolution paper](https://arxiv.org/abs/1609.02907) motivates the symmetric update with a self-link. Repeated averaging can make node features too similar. The [spectral clustering tutorial](https://arxiv.org/abs/0711.0189) describes broader partition methods. For more than two groups, several eigenvectors can supply coordinates for a clustering algorithm. This lab implements the two-way case only.

### Course alignment

The [course page](https://aiengineeringfromscratch.com/learn/math-foundations/graph-theory) and [online lesson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/21-graph-theory/docs/en.md) demonstrate a binary sign split. The [pinned notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/21-graph-theory/docs/en.md), [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/21-graph-theory/code/graph_theory.py), [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/21-graph-theory/code/graph_theory.ts) and [reference guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/21-graph-theory/outputs/skill-graph-analysis.md) also inform this lab. Both full programs handle a multiway case omitted by the short example. Their PageRank demo counts outgoing links equally. Our weighted implementation uses link strength. The Python reference delegates eigendecomposition to NumPy. The local solver uses rotations and checks its results against NumPy.

[Previous · The Fourier Transform](../20-fourier-transform/README.md) · [Next · Stochastic Processes](../22-stochastic-processes/README.md)
