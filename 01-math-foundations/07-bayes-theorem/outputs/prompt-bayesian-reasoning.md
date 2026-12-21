# A practical template for Bayesian reasoning

Use the following structure for diagnosing a hidden system state from an observation.

1. Define one record, the relevant population, the hidden state H and the observed event E. Name alternatives that cover the population exactly once.
2. State the prior frequency of each state and its source. Separate population rates from rates in a selected sample.
3. For each state, write the probability of observing E under that state. Keep the conditioning direction explicit.
4. Multiply each prior by its likelihood. Add the branch weights to obtain the evidence. If the sum is zero, inspect the model and data before making a prediction.
5. Normalize each weight by the evidence. Reconstruct counts in a convenient population to verify the denominator.
6. When more evidence arrives, condition on what has already been observed. Treat duplicate records as one event. Explain any assumption of conditional independence.
7. Distinguish uncertainty about one hidden state from uncertainty about an unknown population rate. Report the operational consequence and limitations separately.

## Worked trace

For 100 records, a 20% cache miss rate gives 20 misses and 80 hits. A slow request occurs in 50% of misses and 5% of hits. These paths produce 10 and 4 slow requests respectively. Among the 14 slow records, the miss share is 10/14 or 71.43%. At a 1% miss rate the same two conditional rates give a posterior of 9.17%. The traffic mix matters.

[Return to the lab](../README.md)
