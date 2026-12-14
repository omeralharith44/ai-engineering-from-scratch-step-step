# Debugging brief for an AI experiment

Use with a minimal reproducible example. Replace private paths and data with synthetic values. Exclude credentials and raw production records.

> Diagnose **[observed behavior]** against **[expected behavior]**. The smallest failing input is **[synthetic fixture]**. Include the exact operation, the expected output for that fixture and the first line where the actual result diverges.
>
> For each relevant tensor, report its axis meanings, shape, dtype, device, finite range and separate NaN and infinity counts. Trace the operation that first breaks the contract. For evaluation problems, check how predictions are joined to labels, which examples cross partitions and whether features were available at prediction time.
>
> Separate observations from hypotheses. Rank possible causes using the evidence. Propose one minimal change, a regression test that would have failed earlier and an independent check of the new result. Flag any remaining assumptions.
>
> For performance problems, verify output equivalence before comparing implementations. Identify the measured region, input size, warm-up, repetition count, profiler overhead and memory domain. Report the smallest useful change and its tradeoffs.

## Example from this lab

Two scores with shape `[2, 1]` and two labels with shape `[2]` produced four errors. Checking only that the final loss was a finite scalar missed the bug. Inspecting the unreduced difference exposed it. After validating the meaning of the last axis, removing only that axis restored one error per ticket.

The [Python calculation](../main.py) supplies an independent answer. The [tensor tests](../tests/test_tensors.py) cover both the two-ticket reproduction and a one-ticket batch where an unrestricted squeeze could remove the batch axis.
