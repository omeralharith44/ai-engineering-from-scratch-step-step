# Choosing a distance or similarity score

[Return to the lab](../README.md) · [Check the scoring functions](../distances.py)

## Start with a failure case

Write down a query, two plausible results and a concrete reason one should rank higher. Specify what should happen if all counts double, a measurement changes units or two counters rise together. A single counterexample often rules out a scoring rule before any indexing work.

| Desired behavior | First candidate | Failure to check |
| --- | --- | --- |
| Pay per unit of absolute error | L1, ascending | A low-value feature with large units dominates |
| Measure straight-line displacement | L2, ascending | Large coordinate changes dominate the sum of squares |
| Enforce a worst-coordinate budget | L-infinity, ascending | Many small errors can accumulate unnoticed |
| Preserve direction under positive rescaling | Cosine similarity, descending | Zero vectors and lost volume information |
| Reward large aligned vectors | Dot product, descending | Large norms can dominate relevance |
| Discount variation along correlated features | Mahalanobis, ascending | Singular covariance or a stale baseline |
| Compare unordered unique tags | Jaccard similarity, descending | Counts and order are discarded |
| Minimize text edits | Levenshtein, ascending | Near spellings can describe different concepts |
| Measure model log loss above the ideal | Forward KL, ascending | Zero predicted mass where observed mass is positive |
| Measure movement across ordered physical bins | One-dimensional W1, ascending | Arbitrary category codes have no physical spacing |

## Example decision

The query has 30 retries and 40 timeouts. Record C doubles both values. When routing by event mix, return C first using cosine similarity. When limiting the worst count change, return E with changes of 7 and -7. For each score, compare the selected IDs with reviewed relevance labels. Without labels these are illustrative product decisions.

## Reusable review prompt

> Review a similarity search proposal using the supplied feature definitions, units, relevance examples, scale constraints and latency budget. Identify the changes that should leave the result invariant. Recommend a score and give its formula, ranking direction and an example computed by hand. Specify normalization, handling of zero vectors and ties, and a counterexample where the rule fails. Describe an exact baseline, a compatible index option if needed, and a test for recall and latency. Flag missing evidence and assumptions. Keep results from synthetic cases separate from observed production measurements.

## Before deploying

1. Freeze feature order, units, model revision, calibration data and indexing transform. Apply compatible transforms to queries and stored records.
2. Test zero vectors, repeated records, ties, mixed units, large values and dimension mismatches. Check whether a library returns similarity, distance or squared distance.
3. Validate usefulness on reviewed queries. Measure approximation separately by comparing the returned top k IDs with exact top k IDs under a documented tie rule. Track latency and memory at the same time.
4. Rebuild affected indexes and recalibrate thresholds whenever the representation or score changes. Keep an exact sample for regression testing.
