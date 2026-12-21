# Diagnosing scalar gradients

Use this guide when a model has a plausible loss but an unexpected update. Run the [detailed trace](../main.py) with `--details` and check the [tests](../tests/test_autodiff.py) before changing the learning rate.

## 1. Record one forward example

In the second row of the [line fit](../network.py), w = 1 and b = 4. The half factor comes from averaging two squared errors.

```text
w = 1 --> multiply by 3 --> 3 --> add b --> 7 --> subtract 10 --> -3 --> square --> 9 --> halve --> 4.5
             slope 3              slope 1          slope 1              slope -6         slope 0.5
```

Trace the same calculation backward from seed 1. The square gets 0.5, the residual gets 0.5 × (−6) = −3, the bias gets −3 × 1 = −3 and the weight gets −3 × 3 = −9. The first row contributes −1 to each parameter. Both rows together give (−10, −4).

## 2. Isolate the failure

| Symptom | Check |
|---|---|
| Correct output, missing derivative | Trace object identity. Copying a number into a new leaf breaks its earlier path. Check tensor detachment or scalar extraction in the objective. |
| Half the derivative of a square | Keep both operand slots in x times x, even though they point to one object. |
| A branch goes missing | Add every edge contribution. Propagate a shared node only after all its uses have contributed. |
| Two identical batches double a gradient | Separate within-graph contributions from repeated writes into PyTorch leaf gradients. Clear the buffer between independent steps. |
| An inactive ReLU gives zeros | Inspect the preactivation and test a positive input as a control. At zero, record the chosen convention. |
| Numerical discrepancy | Probe one coordinate at a time on the same data with h around 1e−5 in double precision. Compare absolute and relative errors and try nearby step sizes. Avoid corners. |

## 3. Verify independently

Run [compare.py](../compare.py) in the project environment. It checks all five neuron inputs in three ReLU regimes and compares the scalar XOR network with tensor operations at every training state. Confirm the reduction (mean or sum), parameter layout, data precision and update count before comparing two runs.
