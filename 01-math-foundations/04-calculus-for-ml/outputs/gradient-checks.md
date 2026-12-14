# Gradient checks for a small scalar objective

Choose a smooth point and keep inputs, randomness, precision and reduction fixed throughout the comparison. Start with double precision.

1. Save the parameter vector. Compute the loss and the proposed gradient at this same vector.
2. Vary only coordinate i. Evaluate the objective at the two neighboring points and divide the change in loss by their actual separation.
3. Compare each result with the corresponding formula or software derivative. Sweep several steps if there is a discrepancy. The step for measuring a slope is independent of the learning rate.
4. Check absolute error near zero. Elsewhere use a scale-aware bound such as `abs(a - b) <= atol + rtol * max(abs(a), abs(b))`. Set tolerances for the function, precision and scale in use.
5. Compare left and right slopes near a corner. A symmetric difference of zero at the origin of the absolute value function hides a missing derivative.
6. For a mean loss over independent examples, duplicate the batch. Both the mean and its gradient should be unchanged within tolerance. A sum scales with the number of copies.
7. Apply one simultaneous update to a fresh copy. Recompute the loss before logging it with the new parameters. If a verified descent direction increases the loss, retry a smaller step on the same batch.

For the [two-row example](../model.py), weight 1 and bias 4 give mean squared error 5 and gradient (-10, -4). A step at rate 0.05 gives (1.5, 4.2) and a new loss of 0.89. The [comparison](../compare.py) verifies the whole 600-step trajectory against NumPy and checks selected derivatives with PyTorch.
