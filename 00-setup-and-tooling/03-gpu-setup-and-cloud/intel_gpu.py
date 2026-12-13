"""Optional OpenCL path for a real GPU. No silent fallback to a CPU device."""

import os
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

os.environ.setdefault("PYOPENCL_NO_CACHE", "1")
import pyopencl as cl


@dataclass(frozen=True)
class Measurement:
    result: np.ndarray
    kernel_ms: float
    total_ms: float


def gpu_device() -> cl.Device:
    for platform in cl.get_platforms():
        devices = platform.get_devices(device_type=cl.device_type.GPU)
        if devices:
            return devices[0]
    raise RuntimeError("No OpenCL GPU found. Run main.py without --opencl for the CPU path.")


def measure_opencl(a: np.ndarray, b: np.ndarray, warmups: int, repeats: int) -> Measurement:
    """Measure the kernel on its own and the full host-to-host operation."""
    if repeats < 1 or warmups < 0:
        raise ValueError("Invalid trial counts")
    if a.ndim != 2 or a.size == 0 or a.shape != b.shape or a.shape[0] != a.shape[1]:
        raise ValueError("This demo requires equal, nonempty square matrices")
    if any(x.dtype != np.float32 or not x.flags.c_contiguous for x in (a, b)):
        raise ValueError("Expected contiguous FP32 inputs")

    context = cl.Context([gpu_device()])
    source = Path(__file__).with_name("matmul.cl").read_text(encoding="utf-8")
    kernel = cl.Program(context, source).build().matmul
    flags = cl.mem_flags
    left = cl.Buffer(context, flags.READ_ONLY, a.nbytes)
    right = cl.Buffer(context, flags.READ_ONLY, b.nbytes)
    output = cl.Buffer(context, flags.WRITE_ONLY, a.nbytes)
    result = np.empty_like(a)
    kernel_times, full_times = [], []
    profiling = cl.command_queue_properties.PROFILING_ENABLE
    with cl.CommandQueue(context, properties=profiling) as queue:
        for run in range(warmups + repeats):
            start = perf_counter_ns()
            cl.enqueue_copy(queue, left, a, is_blocking=True)
            cl.enqueue_copy(queue, right, b, is_blocking=True)
            event = kernel(queue, a.shape, None, left, right, output, np.int32(a.shape[0]))
            # An in-order queue completes the multiply before this blocking read.
            cl.enqueue_copy(queue, result, output, is_blocking=True)
            elapsed = perf_counter_ns() - start
            if run >= warmups:
                kernel_times.append((event.profile.end - event.profile.start) / 1_000_000)
                full_times.append(elapsed / 1_000_000)
    return Measurement(result, median(kernel_times), median(full_times))
