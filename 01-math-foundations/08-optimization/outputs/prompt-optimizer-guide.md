# Choosing an optimizer and diagnosing a run

Record the objective, parameter count, batch size, total examples, update budget, validation metric, precision and available memory. State whether the scheduler advances per update or per epoch.

## Establish a baseline

1. Check a small batch with a known gradient or a finite-difference calculation. Verify that the sign and loss reduction are correct.
2. Try a simple update before adding memory. For an adaptive baseline, Adam with a trial rate of 0.001, moment coefficients 0.9 and 0.999 and epsilon 1e-8 is a starting experiment. Adjust the rate for the actual task.
3. Use the same initialization and data order to isolate a change, then repeat promising configurations with multiple seeds. Compare validation quality and time under equivalent budgets.
4. Keep checkpoints with the optimizer buffers, schedule position and random state. A resumed run should reproduce the next update under deterministic settings.

## Interpret the trace

| Symptom | First check | Follow-up experiment |
|---|---|---|
| Immediate loss explosion | Nonfinite inputs, sign of update and sum versus mean reduction | Reduce the rate and replay the same batch |
| Stalls above a known optimum | Gradient norm and actual rate used | Check for a disconnected parameter or a schedule that decayed too early |
| Alternating coordinates | Different curvature by direction | Test a smaller rate or compare momentum and adaptive scaling |
| Good first crossing followed by spikes | Peak and sustained loss, order of scheduler steps | Compare a fixed rate with a later reduction |
| Noisy mini-batch loss | Re-evaluate a fixed set of observations | Compare batch sizes at equal examples processed |
| Training improves as validation worsens | Data split and validation pipeline | Evaluate earlier checkpoints and regularization |

In the [Rosenbrock experiment](../README.md), halving the rate every thousand updates reduced later Adam spikes but slowed plain gradient descent. Use the entire trajectory before transferring a schedule to a different problem.
