# Choosing a probability model for an API

Start with one observation, its units and the conditions known when it is made. A slow flag, the number of slow requests and a delay in seconds describe different outcomes from the same service.

| Observation | Starting model | Verification |
|---|---|---|
| One request crosses a latency threshold | Bernoulli | Check the eligible request count and that fast and slow cover every request once. |
| Exactly one route is chosen | Categorical | Check the class order, nonnegative masses and unit sum. Check reliability on held-out traffic. |
| A retry delay is randomly spread across fixed bounds | Uniform | Check bounds and compare probabilities over equal-width intervals. |
| Arrivals in a fixed window | Poisson | Compare equal-duration windows with similar rates. Look for bursts and variance much greater than the mean. |
| Time until the next arrival | Exponential | A constant arrival rate and independent increments are strong assumptions. Inspect waiting times by traffic regime. |
| Signed measurement error | Normal | Check symmetry, center and tails. Negative latency itself would be impossible. |

## A short investigation

The synthetic log has 4 slow hits and 10 slow misses. A report dividing 10 by 100 describes the share of all requests that both missed and ran slowly. A service that already knows a request missed needs the rate within 20 misses. Its relevant fraction is 10/20. Inspect numerator and denominator together when two dashboards disagree.

For continuous timing, compare a histogram bin with the area under a density between the bin edges. Unequal widths make raw counts misleading as density heights. Include an open upper interval for long waits.

For model scores, record which outputs are logits, log probabilities or probabilities. Keep rare sequence scores in log space while ranking. Synthetic frequencies check a sampler. Separate evaluation data is required to check real-world confidence.

[Return to the lab](../README.md)
