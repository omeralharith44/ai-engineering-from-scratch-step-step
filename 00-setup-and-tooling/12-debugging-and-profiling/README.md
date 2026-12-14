# 12 · Debugging & Profiling

[Phase 00](../../ROADMAP.md#phase-00) · [Python reference calculation](main.py) · [CPU tensor lab](tensor_lab.py) · [Profilers](profile_scores.py) · [Debugging brief](outputs/prompt-debug-ai-code.md)

## 1. The problem

A job scores two support tickets and reports a finite mean squared error of 0.34. It finishes successfully. A manual calculation gives 0.04. The job compared each score to **both** labels.

This lab reproduces the discrepancy in plain Python, inspects the failing operation in PyTorch and measures two implementations of the corrected calculation. A small CPU training run then shows why the last step can be a poor choice.

## 2. The concept

Debugging asks which operation first breaks an expectation. Profiling asks where a correct implementation spends time and memory. Verify the answer before comparing speed.

The [ticket CSV](../09-data-management/data/tickets.csv) supplies labels. The [split manifest](../09-data-management/outputs/split-manifest.json) assigns the examples to groups. Four illustrative input scores make the case reproducible. The test split stays out of the experiment.

| Split | Ticket | Input score | Urgent label |
|---|---|---:|---:|
| Train | T14 | 0.4 | 0 |
| Train | T5 | 0.6 | 1 |
| Validation | T9 | 0.8 | 1 |
| Validation | T20 | 0.2 | 0 |

A tensor is an array with a shape, an element type (dtype) and a device. Here the contract is one floating-point score and one floating-point label per ticket, both vectors of shape `[B]` on the same device. `B` is the batch size. Other tasks can require different label types and shapes.

## 3. Under the hood

PyTorch aligns dimensions from the right. A size of one can expand to the matching size on the other side. For subtraction, a column `[2, 1]` and a vector `[2]` act like a column and a row. Their difference has shape `[2, 2]`. Reducing that matrix to a mean hides its dimensions.

```mermaid
flowchart LR
    A["Scores [2, 1]"] --> B["Subtract labels [2]"]
    B --> C["Four errors [2, 2]"]
    C --> D["Mean 0.34"]
    A --> E["Remove the known singleton output axis"]
    E --> F["Pair scores [2] with labels [2]"]
    F --> G["Two errors [2]"]
    G --> H["Mean 0.04"]
```

The checked path rejects device and dtype mismatches, incompatible or empty vectors, non-finite inputs and non-finite loss. It checks gradients before each update. A temporary forward hook records the layer's input and output shapes and is removed after the probe.

## 4. Mathematics

Let `pᵢ` be the score for ticket `i` and `yᵢ` its label. Mean squared error (MSE) adds the squared differences for matching IDs and divides by the number of pairs.

```text
MSE = sum((pᵢ - yᵢ)²) / B

T9    (0.8 - 1)² = 0.04
T20   (0.2 - 0)² = 0.04
Mean  (0.04 + 0.04) / 2 = 0.04
```

The unchecked operation includes the two off-diagonal terms.

| Squared error | Label for T9 = 1 | Label for T20 = 0 |
|---|---:|---:|
| Score for T9 = 0.8 | **0.04** | 0.64 |
| Score for T20 = 0.2 | 0.64 | **0.04** |

The all-pairs mean is `(0.04 + 0.64 + 0.64 + 0.04) / 4 = 0.34`. Both means are finite. The larger result is 8.5 times the intended value.

## 5. Visualization

![Training and validation MSE over 20 CPU updates](outputs/loss-curves.svg)

The [chart](outputs/loss-curves.svg) uses actual post-update measurements. The lowest observed validation MSE occurs at step 9. At step 20 training error is lower, while validation error has risen. This pattern is consistent with overfitting. Two validation examples cannot establish how well the model generalizes.

## 6. Build from scratch

[main.py](main.py) checks for duplicated IDs, joins scores to labels by ticket ID and computes a small independent result. For a bounded two-record demonstration it also builds the incorrect all-pairs matrix. The production path in the example uses aligned pairs.

```python
errors = (squared_error(p, y) for p, y in zip(scores, labels, strict=True))
return math.fsum(errors) / len(scores)
```

The [tensor version](tensor_lab.py) corrects the known extra output dimension and validates the result against the Python calculation.

```python
paired = scores.squeeze(-1)
loss = checked_mse(paired, labels).item()
```

For a one-ticket batch, `[1, 1]` becomes `[1]`. A bare `squeeze()` would also remove the batch dimension. Equal shapes still require correct ID alignment.

## 7. Code explanation

- `zip(..., strict=True)` refuses unequal input lengths. The equivalent Java loop would check lengths and use the same index for both arrays. Python tensor subtraction can expand dimensions implicitly, unlike a loop over paired Java array elements.
- `describe` reports shape, dtype, device, NaN and infinity counts. It computes statistics on the finite subset only. `require_finite` rejects invalid values instead of silently discarding them.
- `breakpoint()` is conditional on a shape failure and the `--debug` flag. The console and the local `work/diagnostics.log` receive log messages. The five expected warnings demonstrate shape, numeric, dtype, device and split checks.
- The training fixture uses one linear layer with input `score - 0.5`, initial weight 1 and bias 0.5. The initial output equals the supplied score. It performs 20 CPU updates with SGD and a fixed learning rate of 1.0. Outputs are unrestricted regression values. The settings intentionally expose divergent curves on this tiny fixture.
- The gradient is measured before each update. Both losses are measured after that update. The event writer captures both losses and the gradient norm every step, plus parameter and gradient histograms at steps 1, 5, 10, 15 and 20.
- For `B` records the erroneous difference matrix takes `O(B²)` time and space. Pairwise scoring takes `O(B)` time. Storing all scalar errors costs `O(B)` extra space. Streaming them into the sum avoids retaining that list.

## 8. Execution

### Standard-library calculations

Run from the repository root in PowerShell after the [initial setup](../../README.md#quick-start).

```powershell
$lab = '.\00-setup-and-tooling\12-debugging-and-profiling'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py"
& $python -B "$lab\profile_scores.py"
```

```text
All-pairs errors: [[0.04, 0.64], [0.64, 0.04]]
All-pairs MSE: 0.3400
Paired MSE: 0.0400
```

### PyTorch, pdb and TensorBoard

Install the [optional tools](requirements.txt) for the full lab. The runs below use the CPU.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\tensor_lab.py" --debug
```

At the conditional stop, the following pdb commands inspect the values before the guard raises. The last command continues through the deliberately rejected input.

```text
(Pdb) p scores.shape
torch.Size([2, 1])
(Pdb) p labels.shape
torch.Size([2])
(Pdb) p (scores - labels).shape
torch.Size([2, 2])
(Pdb) p scores.device
device(type='cpu')
(Pdb) p scores.dtype
torch.float32
(Pdb) c
```

In VS Code, the [launch configuration](../../.vscode/launch.json) includes **12 | Inspect tensor shapes**. The device check uses a metadata-only `meta` tensor to exercise the mismatch branch on a CPU machine. No physical GPU is needed.

```powershell
& $python -B "$lab\tensor_lab.py" --record
& $python -B "$lab\profile_scores.py" --lines
& $python -B "$lab\profile_scores.py" --training
& $python -B -m unittest discover -s $lab -v
& $python -B -m pip check
```

```text
Broadcast: shape=(2, 2) MSE=0.3400
Paired: shape=(2,) MSE=0.0400
injected: shape=(2,) dtype=torch.float32 device=cpu nan=1 inf=1
CUDA available: False
step=1 train=0.153664 validation=0.030976
step=9 train=0.111222 validation=2.47289e-07
step=20 train=0.071312 validation=0.0395495
```

Each recording writes event data and a JSON history to a separate ignored directory under `work/runs`. Start the local dashboard with the following command. Open [TensorBoard](http://127.0.0.1:6006/), compare both loss series with smoothing set to zero and stop the server with **Ctrl+C**.

```powershell
& $python -B -m tensorboard.main --logdir "$lab\work\runs" --host 127.0.0.1 --port 6006
```

### Reading the profiles

[profile_scores.py](profile_scores.py) repeats two pairs to make 100,000 comparisons. This workload adds no independent evidence about accuracy. It warms up both methods, alternates their order, checks equal results and measures eight runs per method with `perf_counter_ns`. Profilers run in separate passes.

| Implementation | MSE | Median time in a local run | Peak traced Python allocation |
|---|---:|---:|---:|
| Materialized list | 0.0400 | 9.955 ms | 3,198,640 bytes |
| Streaming sum | 0.0400 | 9.883 ms | 464 bytes |

The time difference is small and varies across runs. The repeatable gain is avoiding the error list. Inputs were allocated before tracing. The snapshot kept the list alive and attributed about 2.4 MB to the error floats and 0.8 MB to list storage.

| Tool | How to interpret it |
|---|---|
| `cProfile` | `ncalls` counts calls. `tottime` excludes callees. `cumtime` includes them. Nested cumulative times overlap. |
| `line_profiler` | The line calling `materialize` accounted for about 98% of the instrumented list version, including the work done by that helper. |
| `tracemalloc` | The peak measures traced Python allocations during scoring. A snapshot identifies allocations still alive when captured. |
| `memory_profiler` | Line-level process memory includes allocator and runtime effects. Its increments can differ from the Python allocation peak. |

The training profile excludes the event writer and warms up the optimizer separately. It recorded 60 calls to `checked_mse` across 20 updates. Each step evaluates the training loss once for the update and then measures both training and validation loss.

## 9. Production approach

Check input IDs, shapes and types before reduction. Log anonymized diagnostics at selected steps, check the first non-finite operation and verify each fix against a known case. High accuracy alone cannot establish leakage. Inspect related groups, future information and the label join.

On CUDA, use device-aware timing and inspect PyTorch's allocated and reserved memory separately. Python allocation traces do not measure GPU memory. Releasing an allocator cache cannot free a live tensor. CUDA profiling was outside this CPU run.

## 10. Real-world applications

A Java endpoint might serialize a batch as `[[0.8], [0.2]]` while its Python consumer expects `[0.8, 0.2]`. Document the batch and output axes, pair IDs explicitly, and test both a single request and a multi-item batch. Keep evaluation data separate from the profiler workload.

[Core tests](tests/test_main.py) · [Tensor and event tests](tests/test_tensors.py) · [Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/debugging-and-profiling) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/12-debugging-and-profiling) · [Broadcasting](https://docs.pytorch.org/docs/2.15/notes/broadcasting.html) · [TensorBoard](https://docs.pytorch.org/docs/stable/tensorboard.html) · [Python profilers](https://docs.python.org/3.14/library/profile.html) · [tracemalloc](https://docs.python.org/3/library/tracemalloc.html)

[Previous · Linux for AI](../11-linux-for-ai/README.md) · [Next · Python for AI Engineering](../13-python-for-ai-engineering/README.md)
