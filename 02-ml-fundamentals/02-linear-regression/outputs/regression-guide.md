# Choosing a regression approach

[Lab](../README.md) · [Training trace](training.csv) · [Held-out residuals](residuals.csv)

## Start from the decision

Estimate a numeric outcome that the caller can use. Specify the observation window, unit, prediction time and cost of an error. For request duration, measure from acceptance through completion in milliseconds. A mean estimate can support capacity planning. A tail latency target needs its own evaluation.

| Evidence | Candidate | Check before relying on it |
| --- | --- | --- |
| Very little signal | Constant training mean | Compare with the current operating rule. Evaluate on independent requests. |
| One varying input and an approximately steady increment | Centered least squares | Plot residuals by input and check the supported range. |
| Several inputs | Multiple linear regression | Fit units and preprocessing on training rows. Inspect redundant columns and use a stable least-squares solver. |
| Repeated curve in residuals | Add a low-degree polynomial term | Compare validation errors and inspect the endpoints. Extrapolation can grow very quickly. |
| Strongly related inputs or unstable fitted weights | Ridge on standardized features | Choose the penalty on validation data. Check whether the errors justify the shrinkage. |
| Large dense design or a stream | Iterative optimization with bounded batches | Measure convergence, total memory and update cost on the actual workload. |

## Read the evidence

- Record training error, validation error and the comparison with a simple policy. Keep the final test examples separate until choices are fixed.
- MAE measures a typical absolute cost in the target unit. RMSE gives large misses more influence. Report both when a few large errors matter.
- R-squared can be negative and is undefined for constant evaluation targets under the mathematical definition. A high score says little about rare, expensive misses.
- Plot actual minus predicted against prediction, time and important input groups. Positive residuals indicate underestimation. Curvature suggests missing structure and a widening band suggests changing error spread.
- Treat coefficients as conditional associations. Correlated predictors can give unstable individual slopes while retaining useful predictions.

## Shipping a duration estimate

Freeze the input names, units, valid ranges and order. Store the intercept and coefficients with a version. Apply the original fitted transform or fold its affine coefficients into the weights exactly once. Replay a known request on both sides of the service boundary. Inspect invalid inputs, drift and future residuals. Preserve a fallback based on measured service behavior.

The [model file](model.json) expects raw jobs ahead and payload in KiB. It was fit on synthetic data. The [curve experiment](curves.csv) has a separate load index and serves only as a diagnostic example.
