# Choosing a dimensionality reduction method

[Lesson](../README.md) · [Observed reconstructions](reconstruction.png) · [Neighbor maps](methods.png)

## Start with the decision

| Goal | Starting point | Measure on representative data |
|---|---|---|
| Compress a dense vector or image | PCA with several component counts | Reconstruction MSE, bytes and latency |
| Feed a classifier | Training-only PCA plus an unreduced baseline | Validation performance, then a final held-out score |
| Investigate a curved low-dimensional pattern | RBF kernel PCA on a small sample | Kernel sensitivity and separation on the target task |
| Inspect nearby observations in two dimensions | t-SNE or UMAP with PCA as a baseline | Neighbor recall, multiple seeds and parameter sensitivity |
| Handle new rows in a service | Saved PCA transform or validated UMAP transform | Output stability on new rows and inference cost |

## Select the size

1. Decide what the distance and feature units mean. Center each column. Scale using training statistics if units differ and equal influence makes sense.
2. Fit only on the training fold. Save the full spectrum for a [cumulative variance plot](variance.png). Look for a bend and record component counts at candidate thresholds.
3. Compare task metrics over a range of counts. Keep the smallest competitive model where resource costs matter. Preserve the original features as a baseline.
4. Freeze the choice and evaluate on unseen rows. Include the cost of storing a projection matrix, centering vector and any scaler.

## Inspect the result

- Two latency readings can collapse to the same score while reversing the slower server. Retaining 90% of variance can erase a complete decision signal.
- For pixel reconstruction, compare the same original scale and report error per entry. With sample covariance, the discarded eigenvalue sum needs the factor (n − 1) / (nd) for training MSE.
- In [t-SNE](perplexity.png), vary perplexity below the sample count. Inspect local relationships across seeds. Check for overlap before making claims about categories.
- In [UMAP](umap.png), vary n_neighbors to change graph scale and min_dist to change packing. Change one setting at a time. Specify the metric and initialization.
- Recompute exact neighbors in the original representation on a manageable sample. Distinguish neighbor identity from label agreement. Avoid interpreting cluster spacing as a calibrated distance.
- With [kernel PCA](rings.png), check how conclusions change with gamma. A dense kernel needs storage quadratic in the number of samples. Out-of-sample scores require consistent centering relative to the training kernel.
- Version feature order, units, mean, scale, components, solver, seed and model together. In a Java service, compare transformed test vectors against a known Python result.
