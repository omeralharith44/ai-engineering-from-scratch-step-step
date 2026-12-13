# Phase 00 · Lesson 03 | GPU Setup & Cloud

[Roadmap](../../ROADMAP.md#phase-00) · [Progress](../../PROGRESS.md) · [Program](main.py) · [Tests](tests/test_compute.py) · [Colab notebook](colab_gpu.ipynb)

**Local findings on 13 December 2026** — Omar's machine has an integrated Intel Iris Xe GPU. It ran matrix multiplication through OpenCL. The installed PyTorch build uses the CPU. In this experiment, PyTorch on the CPU had the shorter end-to-end time at all three matrix sizes.

We followed the [official lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/gpu-setup-and-cloud) and [repository files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/03-gpu-setup-and-cloud). We reviewed `docs/en.md` and `code/gpu_check.py`. The reference lesson has no dedicated tests or outputs directories. We added an OpenCL path to measure the Intel GPU directly.

## 1 · The Problem | Why did the GPU check return False?

In Lesson 01, `torch.cuda.is_available()` returned `False`. That check answers a narrower question than a hardware inventory. We separated the hardware, driver and software checks.

| Question | Check | Local result |
|---|---|---|
| Which display adapter does Windows see? | `Win32_VideoController` | Intel Iris Xe Graphics, status OK, driver `32.0.101.7088` |
| Which processor is installed? | `Win32_Processor` | Intel Core i7-1255U with 10 cores and 12 logical processors |
| How much memory can the OS see? | `Win32_OperatingSystem` | 15.73 GiB total, 4.46 GiB free at the time of the check. Free memory fluctuates |
| Is the NVIDIA utility available? | `Get-Command nvidia-smi` | Absent from PATH. Windows listed only Intel graphics |
| What does this PyTorch build support? | `torch.__version__` and `torch.version.cuda` | `2.15.0+cpu` and `None`. CUDA, XPU and MPS availability checks returned False |
| Can another interface run GPU computations? | Enumerate OpenCL GPU devices and execute a kernel | Intel Iris Xe, OpenCL 3.0 NEO. Execution succeeded |

If a Java service asks Python to score thousands of support tickets, the service cares about how long it waits for the result. Speeding up a single operation may leave the total request time practically unchanged.

## 2 · The Concept | Why matrix multiplication suits GPUs

- **CPU** — A general-purpose processor handles varied tasks and control flow efficiently. It supports parallel execution too. PyTorch reported ten CPU computation threads here.
- **GPU** — A processor designed to run many similar computations in parallel. Imagine a result matrix with a million cells. Each cell can be calculated from an input row and column independently of neighboring output cells.
- **Kernel** — A function that runs on a compute device. In our implementation, one logical work-item calculates one output cell. The device schedules these work-items according to available resources.
- **CUDA** is NVIDIA's parallel computing platform. **OpenCL** is a separate interface for parallel computation. The machine has a working Intel OpenCL driver. **XPU** is PyTorch's interface for supported Intel devices. The [PyTorch list of validated hardware](https://docs.pytorch.org/docs/2.12/notes/get_start_xpu.html) does not include this Iris Xe. Running an OpenCL kernel leaves the installed PyTorch build unchanged.
- **Tensor Cores** are specialized matrix-processing units on supported NVIDIA GPUs. The local benchmark did not use them.

## 3 · Under the Hood | From a computation request to its result

In Python, `A @ B` requests a matrix product. PyTorch selects an implementation based on device and data type. Our local `torch.mm` ran on the CPU. For the GPU path, we wrote an [OpenCL kernel](matmul.cl) and launched it from [intel_gpu.py](intel_gpu.py).

1. Generate two `FP32` matrices in host memory, accessible to the program running the experiment.
2. Create an OpenCL context for the GPU, compile the kernel and allocate input and output buffers before starting the timer.
3. Submit both input matrices through a command queue. Even with shared memory, buffer handling and synchronization can take time.
4. Launch a two-dimensional grid. Each work-item uses `get_global_id` to obtain its column and row and then computes one cell.
5. Read the result with a blocking operation. After stopping the timer, compare every output element against the CPU result.

**Java connection** — Timing only `executor.submit(task)` usually measures task submission. Calling `future.get()` waits for the result. Asynchronous GPU work requires the same distinction. The CUDA path uses `torch.cuda.synchronize()` around timed work. The OpenCL path uses an in-order queue and a blocking read, plus event timestamps for the kernel alone. See [CUDA timing in PyTorch](https://docs.pytorch.org/docs/2.12/notes/cuda.html#asynchronous-execution) and [OpenCL events](https://documen.tician.de/pyopencl/runtime_queue.html).

## 4 · Mathematics | From a dot product to a matrix product

In Lesson 01 we multiplied a vector by itself and summed the products. Here we take one row from the first matrix and one column from the second and apply the same idea.

$$
A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\qquad
B=\begin{bmatrix}5&6\\7&8\end{bmatrix}
$$

$$
C_{ij}=\sum_{k=1}^{p} A_{ik} B_{kj}
$$

- `A` and `B` are the inputs. `C` is the output. The indices `i` and `j` select the output row and column.
- `p` is the number of columns in `A`. It must equal the number of rows in `B`. It tells us how many pairs to multiply per output cell.
- `k` steps through the pairs and `Σ` adds the products. The equation counts from 1. The code indexes from 0.

| Output cell | Row of A | Column of B | Calculation |
|---|---|---|---|
| Top left | [1, 2] | [5, 7] | `1×5 + 2×7 = 5 + 14 = 19` |
| Top right | [1, 2] | [6, 8] | `1×6 + 2×8 = 6 + 16 = 22` |
| Bottom left | [3, 4] | [5, 7] | `3×5 + 4×7 = 15 + 28 = 43` |
| Bottom right | [3, 4] | [6, 8] | `3×6 + 4×8 = 18 + 32 = 50` |

Two square `n × n` matrices produce `n²` output cells. Each cell takes `n` multiplications. For size 1024, the direct algorithm performs 1,073,741,824 multiplications across 1,048,576 output cells. The independence of those cells makes parallel execution attractive.

### Estimate model memory

A parameter is a learned value in a model. `FP32` stores it in 32 bits, or 4 bytes. `FP16` uses 16 bits, or 2 bytes, with different range and precision.

$$
P_{\max}=\left\lfloor\frac{M-R}{2}\right\rfloor
$$

Here `M` is the total memory budget in bytes and `R` is the amount reserved for other work. The floor brackets round down to a whole number of weights. We divide by two because each FP16 weight requires two bytes.

For a hypothetical 8 GB card, reserving 2 GB leaves 6,000,000,000 bytes. Dividing by two gives **3 billion weights**. This reserve is illustrative. Actual memory demand depends on batch size, activations (intermediate results) and runtime context. Training may also require gradients and optimizer state.

**Local memory** — OpenCL reported `7,466,897,408` bytes of global memory, about `6.95 GiB`, shared with the host. One GB is a billion bytes. One GiB is `2³⁰` bytes. Dividing the reported amount by two yields a theoretical 3,733,448,704 weights if the entire amount were available for weights alone. That assumption is impractical. The GPU shares RAM with Windows and other applications. The maximum single buffer allocation was 3,733,448,704 **bytes**. Neither figure guarantees that a particular model will fit. See [Intel's explanation of shared memory](https://www.intel.com/content/www/us/en/support/articles/000020962/graphics.html).

## 5 · Visualization | Where the timer starts and stops

```mermaid
flowchart LR
    A["A and B on host"] --> B["Submit input buffers"]
    B --> C["GPU kernel"]
    C --> D["Read result and wait"]
    D --> E["Compare with CPU"]
    A --> F["PyTorch CPU"]
    F --> E
```

Kernel time covers only the GPU computation. Round-trip time starts before input submission and ends after the result returns, including the wait. Context creation, compilation, memory allocation and result validation are outside both measurements.

## 6 · Build From Scratch | Two implementations of the same idea

The [matmul function](main.py) checks dimensions and supports compatible rectangular matrices. This is the calculation after validation.

```python
result = []
for row in left:
    output_row = []
    for col in range(len(right[0])):
        total = 0
        for k, value in enumerate(row):
            total += value * right[k][col]
        output_row.append(total)
    result.append(output_row)
```

In [matmul.cl](matmul.cl), we specialized the teaching kernel for square matrices. OpenCL distributes rows and columns across work-items. Each work-item retains the inner loop over `k`.

## 7 · Code Explanation | How the program locates a cell

- `enumerate(row)` gives us both the index `k` and its value, similar to an indexed loop in Java. We multiply that value by `right[k][col]` and add the product to the running total.
- OpenCL stores the rows consecutively in one buffer. The element offset is `row * n + col`. The bottom-left cell of a matrix with two columns has offset `1 × 2 + 0 = 2`, the third element in linear storage.
- For input shapes `m × p` and `p × n`, the direct algorithm takes `O(mpn)` time and `O(mn)` space for the result. Square matrices take `O(n³)` time and `O(n²)` output space. Distributing the work changes elapsed time while preserving the multiplication count for this algorithm.
- Our benchmark used integers from −3 through 3 stored as FP32. With size 1024, the largest possible absolute sum is `9 × 1024 = 9216`. These values permit exact element-by-element comparison. General floating-point inputs require suitable tolerances.
- `median_ms` discards two warm-up runs. It then takes the middle of seven timings, the fourth value in sorted order. A single unusually slow run has limited influence on that statistic.

## 8 · Execution | Observed results

We used PowerShell from `C:\Learning\ai-engineering-from-scratch-step-step`. We installed `PyOpenCL 2026.1.5` and its dependencies in `.venv` while keeping the existing NumPy and PyTorch versions. See the [dependency versions](requirements.txt).

```powershell
$lesson = '.\00-setup-and-tooling\03-gpu-setup-and-cloud'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lesson\main.py"
& $python -B "$lesson\main.py" --opencl
& $python -B -m unittest discover -s $lesson -v
& $python -m pip check
```

The manual example produced `[[19, 22], [43, 50]]` and matched PyTorch. The table records one benchmark run. System load, power settings and temperature can affect timings.

| Size of each matrix | PyTorch CPU | OpenCL kernel | OpenCL including transfers and waits | CPU ÷ round trip |
|---|---:|---:|---:|---:|
| 128 × 128 | 0.128 ms | 0.057 ms | 0.431 ms | 0.297× |
| 512 × 512 | 1.673 ms | 2.532 ms | 3.492 ms | 0.479× |
| 1024 × 1024 | 11.921 ms | 20.685 ms | 25.435 ms | 0.469× |

At size 128, GPU computation alone was faster, but the full round trip took longer. At size 1024, even the kernel took longer than PyTorch's optimized CPU implementation. The calculation `25.435 ÷ 11.921 ≈ 2.13` shows that the complete OpenCL path took about 2.13 times as long in this run. The ratio applies to these two implementations and inputs. Other hardware and model training workloads need their own measurements.

The course utility `gpu_check.py` exited with code 0 after finding neither CUDA nor MPS. We ran it from the learning project root using the project interpreter with `-I -B`. We also ran the course page's CPU calculation twice on random `5000 × 5000` inputs. The runs took 1.202 and 1.178 seconds. We recorded no CUDA time for that experiment.

**Verification** — All 12 [tests](tests/test_compute.py) passed without skips. They include a real GPU comparison against the manual Python implementation at size 13, incompatible dimensions, reserved memory and warm-up exclusion. The application, tests and `pip check` exited with code 0.

## 9 · Production Approach | Available hardware and execution cost

- Continue local PyTorch lessons on the CPU. In production, measure representative inputs at realistic sizes. Compare complete request latency and throughput. Optimized matrix libraries can reuse data and exploit hardware more effectively than this teaching kernel. Keeping data on the GPU across several operations can avoid repeated transfers.
- On compatible NVIDIA hardware, check `nvidia-smi` and CUDA support in the PyTorch build, place inputs on the same device and execute a real operation. The [PyTorch installation selector](https://pytorch.org/get-started/locally/) depends on the target platform. We left the local drivers unchanged and did not install CUDA.
- The [Colab notebook](colab_gpu.ipynb) uses synthetic inputs without Drive access or API keys. In [Google Colab](https://colab.research.google.com/), use `Runtime → Change runtime type → GPU` or select `T4` if available on the free tier. The notebook checks the device and compares CPU and CUDA within the same session when supported. [GPU availability, type and usage limits vary](https://research.google.com/colaboratory/faq.html). We executed the code cells locally on the CPU only. We did not upload the notebook or start cloud resources.
- For longer training runs later in the course, compare available memory, task duration, cost and data sensitivity before choosing a cloud GPU. Save checkpoints in suitable storage and release resources after the task.

## 10 · Real World Applications | Support ticket scoring

If Spring Boot sends a single ticket to a Python service and waits for an urgency score, transfers and synchronization may dominate the response time. For thousands of tickets, try grouping inputs into batches. Measure tickets per second alongside waiting time. Choose a device using the measurements for each workload.

**Checkpoint** — The local work for Lesson 03 is complete. Continue with [04 · APIs & Keys](../04-apis-and-keys/).
