# Python pipeline review

Review the supplied change as a data pipeline. Begin with one input record and follow its ID, units, feature order and label from the file to evaluation.

1. Check the reader with a reordered object, a quoted comma, an invalid number and a repeated ID. Identify the first point at which invalid data can enter.
2. Trace two independent calls and two passes over the same data. Record which lists, defaults, cursors or random generators they share.
3. Check that a fixed split covers all expected IDs exactly once. Change one held-out value and compare training statistics and unrelated predictions.
4. Trace the final short batch. Compare accumulated sums and counts with a single full batch. Check the treatment of empty and constant columns.
5. Convert one feature consistently between units. Inspect both distances and decisions. Check the external service contract separately.
6. Verify a common numerical result before comparing implementations. Separate preparation, timing and allocation tracing.

For each confirmed issue, include the location, a minimal reproducible input, the observed consequence, the smallest correction and a regression check. Separate measured results from untested risks. Use synthetic data only.
