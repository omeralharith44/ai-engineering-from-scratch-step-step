# Investigate an axis error

Copy this prompt with small synthetic examples. Omit personal data, credentials and original production payloads.

> Trace the first operation that violates the intended tensor contract. Use the supplied library's axis conventions. State assumptions separately from measured facts. When multiple layouts are plausible, show a tiny value test that distinguishes them.
>
> I will provide the operation and code, the meaning of each axis in order, input and expected output shapes, dtype, device, strides with units, and the observed exception or incorrect value. Include a small, labeled synthetic input if the failure is silent.
>
> 1. Name the free axes, matched axes and reduced axes. Include the batch identity where relevant.
> 2. Derive the expected shape. Show any left padding for broadcasting and each product of lengths used in a reshape.
> 3. Locate the first wrong index, even if the shapes match. Trace a specific scalar from input to output. For paired data, verify that IDs still match.
> 4. Give the smallest supported code change. Distinguish a permutation, insertion or removal of a singleton, a regrouping of entries, and a storage copy.
> 5. Verify the result with a direct loop or an independently calculated value. Include a batch of one and both distinct and equal axis lengths. If execution was unavailable, identify the checks that remain.
> 6. Report temporary allocations that could dominate the output. Explain any restrictions on the proposed view or dtype.

A useful regression case is a tensor of shape (1, 3, 2, 3) with consecutive values from 1 through 18. The channel factors are [1, 10, 100]. The inspected entry [0, 1, 0, 2] should become 90. Change the width to five to expose code that silently used the column index.

[Shape contracts](prompt-tensor-shapes.md) · [Working example](../main.py)
