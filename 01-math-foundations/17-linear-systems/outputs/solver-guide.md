# Choosing a solver for a measured system

[Lab](../README.md) · [Examples](../main.py) · [External checks](../compare.py)

## Start with the question

- Write down the units of every column, every unknown and the target. Distinguish a physical equation from a prediction model.
- Decide if an exact answer is required. Noisy observations may conflict. Identify any constraints, such as nonnegative costs, that ordinary least squares ignores.
- For a small integer example compare the ranks of the matrix and the augmented matrix. With floating-point data estimate numerical rank using singular values and a tolerance linked to scale and measurement quality.
- Record the shape, symmetry, positive definiteness, sparsity and number of right-hand sides. Check whether a factor can be reused.

## Choose the method

Here m counts equations, n counts unknowns, k counts iterations and nnz counts stored nonzero entries. The costs below describe dense methods unless specified.

| Situation | Starting point | Approximate time | Failure to watch for |
| --- | --- | --- | --- |
| Diagonal or triangular, nonzero diagonal | Divide or substitute | O(n) or O(n²) | Zero or very small diagonal |
| Square and full rank | Pivoted LU, or NumPy solve | O(n³) | Near dependence, scaling |
| Same coefficient matrix across requests | Save LU and the permutation | O(n²) per new target | Reusing stale factors after changing features |
| Symmetric positive definite (SPD) | Cholesky | About n³/3 flops to factor | Semidefinite or asymmetric input |
| Tall, independent columns | Householder QR | O(mn²) | A tiny diagonal entry in R |
| Wide or deficient rank | SVD least squares | O(mn min(m,n)) | Small singular values near the chosen cutoff |
| Collinear features with explicit shrinkage | Ridge via augmented QR or SVD | Depends on shape | Units and intercept policy change the penalty |
| Large sparse SPD operator | Preconditioned CG | O(k(nnz + n)) plus preconditioning | A low iteration budget or a false SPD assumption |
| General sparse matrix | Sparse direct solve or GMRES | Depends on fill or iteration count | Sparse factors may become dense |

For an unpenalized intercept, center the feature columns and target, fit the slopes, then recover the intercept from the means. This lab penalizes every coefficient in the explicit design matrix to make the small example reproducible.

## Verify the answer

1. Recompute the original residual, target minus prediction, outside the solver. Report an absolute norm and a scale-aware measure. If the target norm is zero, avoid dividing by it.
2. For ordinary least squares check that the residual is perpendicular to each feature column. For ridge the transpose of the design matrix times the residual should match the penalty times the weights.
3. Report the effective rank and condition number alongside the residual. Perturb one input at its measurement resolution. A tiny residual can coexist with very unstable weights.
4. For an iterative method record tolerance, steps, exit status and a recomputed residual. A budget can expire before convergence.
5. For a predictive system use separate validation data. Repeated rows measure noise at one workload. Distinct workloads help separate setup from per-item cost.
6. Before publishing a benchmark record the solver, data shape, thread limit, setup costs and repeats. Compare the same inputs and validate results separately.

For the two-run example, timing one and three items makes the per-item cost identifiable. Two one-item queries alone only identify a sum. A new workload can supply information that a different solver cannot recover.
