"""Pure math, benchmark methodology and a hardware check on an OpenCL GPU."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import main


class MathTests(unittest.TestCase):
    def test_known_product(self) -> None:
        left = [[1, 2], [3, 4]]
        right = [[5, 6], [7, 8]]
        self.assertEqual(main.matmul(left, right), [[19, 22], [43, 50]])

    def test_rectangular_product_with_negatives(self) -> None:
        self.assertEqual(main.matmul([[1, -1, 2]], [[1], [2], [3]]), [[5]])

    def test_zero_product(self) -> None:
        self.assertEqual(main.matmul([[1, 2]], [[0, 0], [0, 0]]), [[0, 0]])

    def test_invalid_shapes(self) -> None:
        for left, right in (
            ([], [[2]]), ([[1]], [[]]), ([[1, 2]], [[3]]),
            ([[1], [1, 2]], [[1]]), ([[1, 2]], [[1, 2], [3]]),
        ):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                main.matmul(left, right)

    def test_memory_with_reserve(self) -> None:
        self.assertEqual(main.fp16_capacity(8_000_000_000, 2_000_000_000), 3_000_000_000)

    def test_floor_and_empty_budget(self) -> None:
        self.assertEqual(main.fp16_capacity(7), 3)
        self.assertEqual(main.fp16_capacity(8, 8), 0)

    def test_invalid_budget(self) -> None:
        for total, reserve in ((-1, 0), (50, 51), (50, -1)):
            with self.subTest(total=total, reserve=reserve), self.assertRaises(ValueError):
                main.fp16_capacity(total, reserve)


class BenchmarkTests(unittest.TestCase):
    def test_deterministic_inputs_and_torch_agreement(self) -> None:
        a, b = main.inputs(5)
        self.assertEqual(a.dtype, torch.float32)
        self.assertTrue(torch.equal(a, main.inputs(5)[0]))
        self.assertEqual((a @ b).tolist(), main.matmul(a.int().tolist(), b.int().tolist()))

    def test_median_excludes_warmup_and_resists_outlier(self) -> None:
        # Two warmups, then seven observations with a single slow run.
        delays = [90, 90, 2, 3, 1, 4, 5, 6, 100]
        ticks = [t for i, delay in enumerate(delays)
                 for t in (i * 200_000_000, (i * 200 + delay) * 1_000_000)]
        operation = Mock()
        with patch("main.perf_counter_ns", side_effect=ticks):
            self.assertEqual(main.median_ms(operation), 4)
        self.assertEqual(operation.call_count, 9)


class OpenCLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import intel_gpu
        except ImportError as exc:
            raise unittest.SkipTest(f"Optional OpenCL dependency missing: {exc}") from exc
        cls.gpu = intel_gpu

    def test_refuse_non_square_inputs(self) -> None:
        matrix = np.ones((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            self.gpu.measure_opencl(matrix, matrix, 0, 1)

    def test_refuse_wrong_precision_and_invalid_repeat_count(self) -> None:
        matrix = np.ones((2, 2), dtype=np.float64)
        with self.assertRaises(ValueError):
            self.gpu.measure_opencl(matrix, matrix, 0, 1)
        with self.assertRaises(ValueError):
            self.gpu.measure_opencl(matrix, matrix, 0, 0)

    def test_actual_gpu_matches_manual_result(self) -> None:
        try:
            device = self.gpu.gpu_device()
        except (RuntimeError, self.gpu.cl.LogicError) as exc:
            self.skipTest(str(exc))
        self.assertTrue(device.type & self.gpu.cl.device_type.GPU)
        a, b = main.inputs(13)
        measured = self.gpu.measure_opencl(a.numpy(), b.numpy(), 1, 3)
        self.assertEqual(measured.result.tolist(), main.matmul(a.int().tolist(), b.int().tolist()))
        self.assertGreater(measured.kernel_ms, 0)
        self.assertGreater(measured.total_ms, 0)
