# Choosing a score for a probability forecast

[Worked examples](../README.md) · [Probability functions](../information.py) · [Logit functions](../classification.py)

## Start with the available data

| Available input | Metric | Decision it supports |
|---|---|---|
| Probability of the realized outcome | Surprise | Find expensive individual errors |
| One reference distribution | Entropy | Estimate the best average score under that information |
| Reference and forecast with the same classes | Cross-entropy | Score the forecast against observations |
| Two distributions with a specified direction | KL divergence | Isolate the cost of using Q for events from P |
| Joint counts of an input and label | Conditional entropy and mutual information | Estimate the value of seeing the input |
| Labels and raw scores | Mean negative log-likelihood | Compare classifiers on the same examples |
| Correct token indices and logits | Perplexity | Interpret mean token loss in equivalent uniform choices |

## Diagnose a plateau

1. Inspect the information available to the predictor. Pool labels only when the predictor must give them the same probabilities.
2. Compare its mean loss with the entropy within each pool. Weight pools by their observation counts. The difference is an average KL divergence.
3. For seven successes in ten requests, a shared 50% forecast costs 0.693147 nats. Matching 70% saves 0.082283. The remaining 0.610864 is the best constant score on this sample.
4. Split by an input known at prediction time. In the example, size reduces the fitted score to 0.547596. Check the result on new observations before changing the service.

## Inspect the scoring contract

- Keep class order and units explicit. Natural logarithms produce nats. Divide by the natural logarithm of two for bits.
- Keep zero-weight outcomes out of the sum. A positive label frequency at zero predicted probability gives infinite loss. Investigate whether the zero comes from the model, rounding or missing data.
- Prefer log probabilities computed from logits. Passing a softmax result to a loss that performs its own softmax changes the distribution.
- A negative individual KL contribution is legal. A materially negative total indicates a problem with weights, normalization, sign or implementation.
- Mutual information is symmetric. KL is directional. An input can be informative because of leakage or a small sample. Independently weak inputs can form a useful pair.
- Report the total loss, number of scored items, mean, log base and evaluation split. For perplexity, also specify tokenizer, context and masking. Exponentiate the mean in nats or raise two to the mean in bits.
- Forecast confidence and correctness differ. A low-entropy prediction can be confidently wrong. Pair log loss with calibration checks and task-specific outcomes.

See the [loss curve](loss-curve.svg) for the distinction between a fixed source and a changing forecast.
