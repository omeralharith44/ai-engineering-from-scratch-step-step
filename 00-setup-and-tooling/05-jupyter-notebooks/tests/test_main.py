"""Exercise the reusable Python functions independently of Jupyter."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from main import THRESHOLDS, count_urgent, load_scores, queue_report


class TicketTests(unittest.TestCase):
    def test_fixture_matches_the_five_example_scores(self) -> None:
        self.assertEqual(load_scores(), (0.20, 0.55, 0.68, 0.70, 0.93))

    def test_baseline_counts(self) -> None:
        scores = load_scores()
        self.assertEqual([count_urgent(scores, t) for t in THRESHOLDS], [4, 2, 1])

    def test_boundary_and_ties_are_inclusive(self) -> None:
        self.assertEqual(count_urgent([0.69, 0.70, 0.70], 0.70), 2)
        self.assertEqual(count_urgent([0.0, 1.0], 0.0), 2)
        self.assertEqual(count_urgent([0.0, 1.0], 1.0), 1)

    def test_empty_and_single_pass_iterables(self) -> None:
        self.assertEqual(count_urgent([], 0.70), 0)
        self.assertEqual(count_urgent(iter([0.3, 0.8]), 0.70), 1)

    def test_invalid_threshold_even_without_scores(self) -> None:
        for value in (-0.01, 1.01, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                count_urgent([], value)

    def test_invalid_score(self) -> None:
        for score in (-0.01, 1.01, False, float("nan"), float("-inf")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                count_urgent([0.90, score], 0.50)

    def test_malformed_csv(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            for csv_text in ("ticket\nT1", "ticket,score\nT1,", "score\ntext"):
                with self.subTest(csv_text=csv_text), self.assertRaises(ValueError):
                    path.write_text(csv_text, encoding="utf-8")
                    load_scores(path)

    def test_interleaving_thresholds_cannot_change_reports(self) -> None:
        scores = load_scores()
        first = queue_report(scores, 0.70)
        self.assertEqual(first, "Threshold 0.70 | 2 urgent")
        self.assertEqual(queue_report(scores, 0.90), "Threshold 0.90 | 1 urgent")
        self.assertEqual(queue_report(scores, 0.70), first)

    def test_report_preserves_a_cutoff_just_above_a_score(self) -> None:
        self.assertEqual(queue_report([0.70], 0.701), "Threshold 0.701 | 0 urgent")


if __name__ == "__main__":
    unittest.main()
