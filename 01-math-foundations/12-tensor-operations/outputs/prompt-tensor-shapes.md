# Shape contracts for tensor operations

Use this checklist before changing an axis. A correct result needs both the expected dimensions and matching identities at the coordinates being combined. Record dtype, device, logical order and stride units separately.

| Intent | Input contract | Output or action | Value to check |
|---|---|---|---|
| Pair a score with its label | One score per ID, same order | Convert (B, 1) to (B,) with `squeeze(-1)` when labels are (B,) | One error per ID, even at B = 1 |
| Add one bias per feature | (B, T, D) and (D,) | Direct trailing-axis broadcast | Same feature shift at every position |
| Scale image channels | (N, C, H, W) and C factors | Reshape factors to (1, C, 1, 1) | Width changes leave the factor unchanged |
| Convert NHWC to NCHW | (N, H, W, C) | PyTorch `x.permute(0, 3, 1, 2)` | Pixel [n, h, w, c] moves to [n, c, h, w] |
| Restore NHWC | (N, C, H, W) | NumPy `x.transpose(0, 2, 3, 1)` | Round trip matches every value |
| Merge contiguous features | (B, C, H, W) | `x.reshape(B, -1)` | One row per input ID |
| Matrix product | (..., M, K) and (..., K, N) | (..., M, N) with broadcast batch prefixes | One row-column dot product |
| Dense projection | (..., I) with weight (O, I) | `x @ weight.T` plus bias (O,) | Feature order matches training |
| Join existing axes | All lengths match outside join axis | Sum lengths on the chosen axis | Boundary between last old and first new value |
| Stack examples | Identical input shapes | Add a new axis | Example order matches IDs |
| Image convolution input | Batched NCHW with C expected input channels | Check channel count and grouping | Distinguish RGB and grayscale |
| Embedding lookup | Integer indices in table range | Add the feature width to the index shape | A selected row matches the requested ID |
| Channel normalization | (N, C, ...) with C parameters | Align parameters with channel axis | Parameters remain fixed across spatial positions |
| Probability normalization | One independent distribution per row | Reduce along intended class or source axis | Each distribution sums to one |
| Split heads | (B, T, E) with E divisible by H | (B, T, H, E/H), then (B, H, T, E/H) | A feature stays at the same token position |
| Merge heads | (B, H, T, D) | Swap H and T, then reshape to (B, T, H×D) | Split and merge recover the input |

For reshape, multiply the input and output lengths. For broadcast, align on the right and accept equal lengths or a singleton. For a view, check which groups of dimensions the strides allow. A contiguous copy preserves the current logical order. It cannot recover an earlier incorrect permutation.

[Worked examples](../README.md) · [Debugging prompt](prompt-tensor-debugger.md)
