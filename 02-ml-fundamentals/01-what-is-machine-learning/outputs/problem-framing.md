# From a service complaint to a testable prediction

[Lesson](../README.md) · [Example inputs](../examples/windows.csv) · [Recorded model](six-minute-model.json)

## A filled example

| Decision | Specification |
| --- | --- |
| Operational need | Show a warning to the operator if the next minute is likely to be slow. Keep the existing alert in place. |
| Prediction time | At the end of the current minute, before observing any requests in the next minute. |
| Unit of analysis | One service and one minute with a valid snapshot. Only evaluate windows with a measurable next-minute latency. |
| Inputs | Integer jobs waiting and busy workers, each from zero through ten. Both are available at prediction time. |
| Target | Next minute's 95th percentile of request latency exceeds 300 ms. Exactly 300 ms belongs to the normal class. |
| Task | Supervised binary classification. The experiment simulates labels and snapshots directly. |
| Exclusions | No next-minute latency, eventual alert, incident resolution or future retry count. |
| Comparisons | Guess from training frequencies, predict the most frequent training label, or warn at five queued jobs. |
| Evaluation | Use accuracy for the balanced simulation. Check missed slow periods, false alarms per shift and operating costs separately before making a release decision. |
| Deployment gate | Evaluate on future service periods, group related incidents and agree on tolerable miss and alert rates. Replay as a shadow prediction before changing behavior. |
| Failure plan | Keep a deterministic alert for observed threshold breaches. Flag missing features and workload changes. Preserve the previous model and feature contract for rollback. |

A direct threshold answers whether a completed minute was slow. Forecasting the next minute needs evidence. If a queue threshold already meets the operational target at lower cost, keep that rule.

## Reusable decision record

1. Identify the action, decision maker, prediction time and useful lead time.
2. Specify the outcome, observation window, unit, source of labels and handling of missing outcomes.
3. List available inputs with type, units, timestamp and expected relationship to the outcome. Remove future information and identifiers that accidentally reveal the answer.
4. Choose the task from the required output and feedback available. Document situations where deterministic logic is sufficient.
5. Name an existing policy and a trivial baseline. Define how to measure success and how each kind of error affects users.
6. Separate training, validation and final evaluation. Group related examples and respect time. Keep a record of data versions and split membership.
7. Specify limits, fallback behavior, monitoring and a reason to stop. Check whether taking action changes which outcomes can be observed.
