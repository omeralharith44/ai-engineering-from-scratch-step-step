# Graph analysis guide

[Lab](../README.md) · [Six-node example](../main.py) · [Connectivity results](connectivity.csv)

## Define the data

1. Choose the entity represented by each node and the meaning of an edge. Include isolated nodes in the node list.
2. Decide whether the relationship is directed. A call from one service to another does not imply a reverse dependency.
3. Specify units and weight meaning. Routing minimizes accumulated cost. Averaging emphasizes strong links. Specify how repeated observations change an edge.
4. Fix the mapping from node IDs to feature rows. Record the time boundary, direction and feature versions with the snapshot.

## Select a method

| Goal | Start with | Check |
|---|---|---|
| Fewest links | BFS | Each parent is one layer closer to the source |
| Cheapest additive route | Dijkstra with nonnegative costs | Sum the weights on the reconstructed path |
| Reachable nodes | BFS or DFS | Follow arrows in the intended direction |
| Separate pieces | One traversal per unseen component | For directed graphs choose weak or strong connectivity |
| Two groups on a connected undirected network | Sign of the second Laplacian eigenvector | Check sensitivity to weights, ties and nearly repeated eigenvalues |
| Link-based importance | PageRank | Scores sum to one, including nodes with no outgoing links |
| Local features | Synchronous neighbor aggregation | Validate the feature order, denominator and self-link policy |

## Diagnostics

- The undirected degree sum should equal twice the number of edges. A degree histogram can reveal hubs. The largest degree alone says little about the importance of a bridge.
- The adjacency and Laplacian of an undirected network should be symmetric. Every combinatorial Laplacian row should sum to zero. Verify eigenpairs by multiplying the matrix by the proposed vector.
- Treat a tiny eigenvalue as a numerical clue. Confirm disconnected pieces with traversal. Relabeling two clusters can reverse all signs without changing group membership.
- Edge cases include a single node, an isolated row, a sink, a cycle and a missing destination. A missing path has no finite cost.
- With a fixed graph and weights, simultaneous updates should be independent of node numbering. Repeated averaging can wash out differences. Compare several depths with a simple baseline.
