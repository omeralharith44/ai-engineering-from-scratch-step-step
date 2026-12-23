# Statistical testing for a model or service change

[Lab notes](../README.md) · [Worked comparison](../main.py)

## Define the decision

Write down the deployment population, independent unit, primary endpoint, reference version, candidate version and units. Specify whether positive or negative changes are better. Set a minimum useful change and guardrail limits in product units. Choose the confidence level, relevant family of tests, sample size and stopping rule in advance.

## Select the analysis

| Design | Target | Starting method | Main check |
| --- | --- | --- | --- |
| One group versus a fixed reference | Mean | One-sample t test | Independent observations and a credible model for the mean |
| Same workloads on two versions | Mean change | Paired t interval | Inspect differences, match IDs and assess dependence |
| Separate randomized groups | Mean change | Welch interval | Use the randomization unit and inspect tails |
| Same test cases, binary outcomes | Difference in error rates | McNemar test | Retain counts of the two types of discordant pair |
| Counts versus fixed probabilities | Goodness of fit | Chi-square test | Independent events, sufficient expected counts and matching totals |
| Independent groups, ordinal outcomes | Distributional ordering | Mann–Whitney U | State the target and consider differences in shape |
| Paired continuous outcomes | Symmetric location shift | Wilcoxon signed-rank | Symmetry of differences, ties and zeros |
| Several independent groups | Mean or rank comparison | ANOVA, Welch ANOVA or Kruskal–Wallis as appropriate | Distributional assumptions, variance structure and planned contrasts |
| Nonlinear metric on paired cases | Change in the metric | Resample complete pairs and recompute both metrics | Keep clusters together and check degenerate resamples |

When observations share a session or source, resample independent groups or use a design that accounts for their dependence. An ordinary paired t test on overlapping validation folds can understate the uncertainty. A rank test cannot repair a split that leaks information.

## Interpret and report

1. Include sample size in independent units, both group summaries, the signed change and its unit.
2. State the interval method, confidence level, null value, alternative and assumptions. Include the test statistic, degrees of freedom when applicable, and p-value.
3. Report the effect size definition. A pooled independent SD and the SD of paired differences answer different questions.
4. Adjust for the prespecified testing family if applicable. Log all analyses, including adverse and unresolved outcomes.
5. Compare the interval to zero and the minimum useful change separately. Confirm any release guardrails on representative held-out workloads.

## Worked decision record

A synthetic comparison measured eight matched workloads. The baseline averaged 102.5 ms and the candidate averaged 100.5 ms. The mean B minus A was -2 ms, with a two-sided paired t interval of [-3.672, -0.328] ms at 95% confidence. The t statistic was -2.8284 on seven degrees of freedom and the p-value was 0.02546. The paired standardized change was -1.

The example requires evidence of a saving of at least 3 ms. The interval includes smaller savings, so this result alone would leave that condition unmet. The paired percentile bootstrap gave [-3.25, -0.75] ms from the same eight workloads. More representative independent workloads would improve the evidence. More bootstrap replicates alone would only reduce simulation noise.
