# Numerical debugging prompt

Use a small synthetic reproduction with the same shapes, scales, masks and dtypes. Exclude private records, tokens and raw production payloads.

> Identify the earliest numerical failure in the supplied computation. Separate measured observations from possible causes. State what is still unknown. Preserve the objective when proposing a mathematically equivalent calculation. Flag any modification that changes the objective or update rule.
>
> I will provide the operation order, expected invariant, first suspicious value, relevant shapes and axes, dtypes at each boundary, device, approximate range, and a minimal input. If available I will include gradient norms before and after unscaling, optimizer settings and the last finite step.
>
> 1. Trace inputs, casts, raw scores, exponentials, reductions, loss, backward values and updates in order. Name the first failing stage, tensor and coordinate.
> 2. Compare at the same precision, then repeat with a wider reference. Check whether distinct inputs survived conversion. Check both finite values and unexpected zeros.
> 3. Identify a single change that isolates the likely cause. Include a hand-computable expected value and a counterexample that would have escaped simple range checks.
> 4. Present a minimal correction and one regression test. Check the original failing input and a typical input. Include measured error and an appropriate tolerance when possible.
> 5. State which paths were executed and which require further evidence.

| Observation | First useful comparison |
|---|---|
| Non-finite softmax | Largest score, maximum subtraction, exponential sum and intended class axis |
| Probability row sums to one but looks overconfident | Compare with a common offset removed before exponentiation |
| Infinite loss with finite logits | Direct log probabilities versus a logarithm of already rounded probabilities |
| Negative variance | Raw moments versus centered or online variance using the same stored inputs |
| Zero spread or sudden ties | Inspect spacing and uniqueness before and after casting |
| Vanishing update | Compare an unscaled gradient to the same derivative scaled before backward, then restored |
| Large or non-finite gradients | Inspect input scale, loss, learning rate, invalid operations and scale overflow before clipping |
| Unstable gradient check | Hold randomness fixed, scan step sizes, avoid corners and verify every coordinate |
| Divergent service output | Verify feature order, units, dtype, finite checks, model mode, reductions and device |

For a minimal probability regression, use scores (0, 1, 2), (100, 101, 102), (-105, -104, -103) and (-120, -119, -118). The last class should have probability about 0.665241 in each case. An output of (0, 0, 1) is finite and normalized but fails this check.

[Back to the lab](../README.md) · [Guard implementation](../stable.py) · [Regression tests](../tests/test_stable.py)
