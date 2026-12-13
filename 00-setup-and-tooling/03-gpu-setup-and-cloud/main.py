"""Phase 00 / 03. Check the math before timing real FP32 matrix products."""

import argparse
from collections.abc import Callable
from statistics import median
from time import perf_counter_ns

import torch

Matrix = list[list[int]]
WARMUPS = 2
REPEATS = 7


def matmul(left: Matrix, right: Matrix) -> Matrix:
    """Multiply two nonempty rectangular matrices in plain Python."""
    if not left or not right or not left[0] or not right[0]:
        raise ValueError("A matrix must have rows and columns")
    for matrix in (left, right):
        if any(len(row) != len(matrix[0]) for row in matrix):
            raise ValueError("Uneven row lengths")
    if len(left[0]) != len(right):
        raise ValueError("Left column count must equal right row count")

    result = []
    for row in left:
        output_row = []
        for col in range(len(right[0])):
            total = 0
            for k, value in enumerate(row):
                total += value * right[k][col]
            output_row.append(total)
        result.append(output_row)
    return result


def fp16_capacity(total_bytes: int, reserved_bytes: int = 0) -> int:
    """Weights only. The caller supplies a hypothetical memory budget."""
    if not 0 <= reserved_bytes <= total_bytes:
        raise ValueError("Reserve must be within the total budget")
    return (total_bytes - reserved_bytes) // 2


def median_ms(operation: Callable[[], None]) -> float:
    """The operation must return only after the work has finished."""
    samples = []
    for run in range(WARMUPS + REPEATS):
        start = perf_counter_ns()
        operation()
        elapsed = perf_counter_ns() - start
        if run >= WARMUPS:
            samples.append(elapsed / 1_000_000)
    return median(samples)


def inputs(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Small integral FP32 values keep every partial sum exact for these sizes.
    rng = torch.Generator().manual_seed(42)
    a = torch.randint(-3, 4, (size, size), generator=rng, dtype=torch.float32)
    b = torch.randint(-3, 4, (size, size), generator=rng, dtype=torch.float32)
    return a, b


def benchmark(size: int, use_opencl: bool) -> None:
    a, b = inputs(size)
    expected = torch.empty_like(a)

    def on_cpu() -> None:
        torch.mm(a, b, out=expected)

    cpu_ms = median_ms(on_cpu)
    print(f"{size}x{size} | PyTorch CPU {cpu_ms:.3f} ms")
    if torch.cuda.is_available():
        x, y = a.cuda(), b.cuda()
        out = torch.empty_like(x)
        torch.cuda.synchronize()

        def on_cuda() -> None:
            torch.mm(x, y, out=out)
            torch.cuda.synchronize()

        cuda_ms = median_ms(on_cuda)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        print(f"  CUDA compute {cuda_ms:.3f} ms | CPU/compute {cpu_ms / cuda_ms:.3f}x | exact match")

    if use_opencl:
        from intel_gpu import measure_opencl

        timing = measure_opencl(a.numpy(), b.numpy(), WARMUPS, REPEATS)
        torch.testing.assert_close(torch.from_numpy(timing.result), expected, rtol=0, atol=0)
        print(f"  OpenCL kernel {timing.kernel_ms:.3f} ms | round trip {timing.total_ms:.3f} ms")
        print(f"  CPU/round trip {cpu_ms / timing.total_ms:.3f}x | exact match")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencl", action="store_true", help="Also run the optional OpenCL GPU kernel")
    args = parser.parse_args()

    left = [[1, 2], [3, 4]]
    right = [[5, 6], [7, 8]]
    manual = matmul(left, right)
    if manual != (torch.tensor(left) @ torch.tensor(right)).tolist():
        raise RuntimeError("Reference calculation failed")
    print("Python and PyTorch:", manual)
    print(f"PyTorch {torch.__version__} | CPU threads {torch.get_num_threads()}")
    print(f"CUDA build {torch.version.cuda} | CUDA available {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"{gpu.name} | total {gpu.total_memory / 1e9:.2f} GB")
        print(f"FP16 weights-only ceiling: {fp16_capacity(gpu.total_memory):,}")
    if args.opencl:
        from intel_gpu import gpu_device

        device = gpu_device()
        print(f"OpenCL GPU: {device.name} | unified memory {bool(device.host_unified_memory)}")
        print(f"Reported global memory: {device.global_mem_size / 2**30:.2f} GiB")

    print(f"FP32 | {WARMUPS} warmups | median of {REPEATS} runs")
    for size in (128, 512, 1024):
        benchmark(size, args.opencl)
    print(f"Example only: 8 GB minus 2 GB reserve -> {fp16_capacity(8_000_000_000, 2_000_000_000):,} FP16 weights")


if __name__ == "__main__":
    main()
