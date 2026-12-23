# Choosing a sampling strategy

[Return to the lab](../README.md) · [Recorded token runs](token-sequences.txt)

## State the target first

For a service dashboard, specify the population, time window, independent unit and required statistic. For generation, specify the distribution to draw from and how the output will be evaluated. For gradient estimation, state the objective and which parameters affect the draw.

| Need | Start with | Check before trusting the result |
| --- | --- | --- |
| Discrete events with known weights | Cumulative intervals | Nonnegative masses, finite positive total, zero and boundary draws |
| Known invertible CDF | Inverse transform | Endpoints, tail accuracy, units of the rate or scale |
| Gaussian noise | Box–Muller or a validated library sampler | Mean, spread and correlation of coordinates |
| Bounded region with a known upper curve | Rejection | Full envelope, expected acceptance and finite proposal budget |
| Estimate under a different known population mix | Importance weights | Positive proposal support, conditional distributions, extreme weights and weight ESS |
| Cover every traffic type | Stratified sampling | Restore population shares and assess within-group variance |
| Integrate a function | Monte Carlo with independent repetitions | RMSE or standard error, finite variance and the cost per draw |
| Unnormalized density | Metropolis–Hastings | Correct forward and reverse proposal terms, repeated states and exploration |
| Tractable conditional draws | Gibbs | Correct conditioning order and mixing under strong correlations |
| Score-based token choice | Temperature with an optional top-k or top-p filter | Probability mass after filtering, token ID order, quality and diversity |
| Gradients for a Gaussian draw | Reparameterization | Compare derivatives while holding noise fixed |
| Gradients for a discrete choice | Gumbel-Softmax relaxation | Difference between hard decisions, relaxed gradients and bias |

## Worked deployment check

The replay chooses slow calls with probability 0.5 and the service sees them with probability 0.1. Record the ratio 0.2 on each slow call. Fast calls get weight 1.8. Preserve the original observations and report the replay mean and the traffic-weighted mean with separate names. If inclusion depends on latency within a group, the group ratio alone is insufficient.

## Review a run

1. Freeze the seed, data version, units, dimensions and scoring policy in the experiment configuration.
2. Check an analytic example and compare two implementations using the same uniforms or noise.
3. Run independent repetitions to measure estimation error. Use chain-specific diagnostics for dependent draws.
4. Inspect the tail and coverage. Record the reason for discarding a point, suppressing a token or stopping a chain.
5. Choose thresholds using representative workloads. A decoding temperature cannot establish factual accuracy and a high acceptance rate cannot establish convergence.
