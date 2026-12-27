# Choosing a stochastic process

| Question | Model | First check | Failure to watch |
| --- | --- | --- | --- |
| How often do delays cluster? | Finite Markov chain | Compare predicted and held-out run lengths | Outage age or load changes the transition law |
| How far does accumulated error spread? | Random walk | Compare RMS against the square root of step count | Correlated or biased increments |
| How should a fluctuation scale across time grids? | Brownian increments | Keep total time fixed and compare endpoint variance | Scaling noise by elapsed time instead of its square root |
| Do gradients and noise explore both wells? | Langevin dynamics | Vary the step and compare occupancy at equal elapsed time | Discretization bias and rare transitions |
| Can an unnormalized target be sampled? | Metropolis-Hastings | Compare traces, moments and mode occupancy from dispersed starts | Dropping repeated states or ignoring asymmetric proposals |
| Which configuration has low energy? | Simulated annealing | Track best energy over several restarts | Treating cooled draws as stationary samples |
| How much of a signal survives? | Forward diffusion | Track the product of per-step retention factors | Using hidden noise as a deployment input |

## Monitoring contract

A service at equilibrium with a slow fraction of 0.25 and slow-to-slow probability of 0.7 has a four-reading slow-window probability of 0.08575. A run of six slow readings contributes three such windows. An alert policy with a cooldown may emit a single alert. Store the sampling interval, threshold, state order and policy separately.

Preserve time order in validation. Estimate each row by dividing transition counts by departures from that state. An unseen source has no empirical row. Flag the missing coverage and document any smoothing decision. For irregular time gaps, compare only matching intervals or model the elapsed time explicitly.

[Return to the lesson](../README.md)
