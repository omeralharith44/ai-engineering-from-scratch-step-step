"""Correctness checks independent of the optional profiling tools and PyTorch."""

import math
import subprocess
import sys
import tracemalloc
import unittest

from main import LAB, check_ids, load_batches, paired_mse, squared_error
from profile_scores import list_mse, peak_bytes


class TicketTests(unittest.TestCase):
    def test_validation_scores_are_paired_by_id(self) -> None:
        scores, labels = load_batches()["validation"]
        self.assertEqual(scores, [0.8, 0.2])
        self.assertEqual(labels, [1.0, 0.0])
        self.assertAlmostEqual(paired_mse(scores, labels), 0.04)

    def test_all_pairs_and_aligned_pairs_are_different(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", str(LAB / "main.py")],
            text=True,
            capture_output=True,
            check=True,
            timeout=20,
        )
        self.assertIn("All-pairs MSE: 0.3400", result.stdout)
        self.assertIn("Paired MSE: 0.0400", result.stdout)
        self.assertIn("INFO", result.stderr)

    def test_split_overlap_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "T9 repeated"):
            check_ids({"train": ["T1", "T9"], "test": ["T9"]})

    def test_within_split_duplicate_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "repeated"):
            check_ids({"train": ["T1", "T1"]})

    def test_empty_and_unequal_lengths_are_rejected(self) -> None:
        for method in (paired_mse, list_mse):
            for scores, labels in (([], []), ([1.0], []), ([0.0], [0.0, 1.0])):
                with self.subTest(method=method, labels=labels), self.assertRaises(
                    ValueError
                ):
                    method(scores, labels)

    def test_nonfinite_and_overflow_are_rejected(self) -> None:
        for score in (math.nan, math.inf, -math.inf, 1e300):
            with self.subTest(score=score), self.assertRaises(ValueError):
                squared_error(score, 0.0)

    def test_both_methods_give_the_same_answer(self) -> None:
        for size in (1, 7, 100):
            scores = [i / size for i in range(size)]
            labels = [float(i % 2) for i in range(size)]
            self.assertAlmostEqual(list_mse(scores, labels), paired_mse(scores, labels))

    def test_failed_measurement_releases_its_tracer(self) -> None:
        if tracemalloc.is_tracing():
            self.skipTest("An external tracer owns this process")
        with self.assertRaises(ValueError):
            peak_bytes(list_mse, [], [])
        self.assertFalse(tracemalloc.is_tracing())


if __name__ == "__main__":
    unittest.main()
