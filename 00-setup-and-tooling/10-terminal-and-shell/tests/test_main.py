"""Exercise real command-line streams and the streaming summary contract."""

import subprocess
import sys
import unittest
from pathlib import Path

from main import summarize

PROGRAM = Path(__file__).resolve().parents[1] / "main.py"


def cli(*args: str, data: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(PROGRAM), *args],
        input=data,
        capture_output=True,
        text=True,
        timeout=30,
    )


class ProcessTests(unittest.TestCase):
    def test_stdout_is_data_and_stderr_is_diagnostic(self) -> None:
        result = cli("simulate", "--epochs", "3")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "INFO simulation epochs=3\n")
        self.assertEqual(
            result.stdout.splitlines(),
            ["epoch=1 loss=1.0000", "epoch=2 loss=0.5000", "epoch=3 loss=0.3333"],
        )

    def test_default_run_produces_one_hundred_rows(self) -> None:
        result = cli("simulate")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(result.stdout.splitlines()), 100)
        report = cli("summarize", data=result.stdout)
        self.assertEqual(report.returncode, 0)
        self.assertEqual(report.stdout, "epochs=100 first=1.0000 last=0.0100\n")
        self.assertEqual(report.stderr, "")

    def test_partial_output_fails_at_both_stages(self) -> None:
        source = cli("simulate", "--fail-at", "4")
        self.assertEqual(source.returncode, 3)
        self.assertEqual(len(source.stdout.splitlines()), 3)
        self.assertIn("ERROR interrupted before epoch=4", source.stderr)
        report = cli("summarize", data=source.stdout)
        self.assertEqual(report.returncode, 1)
        self.assertEqual(report.stdout, "")
        self.assertIn("Expected 100 epochs, received 3", report.stderr)

    def test_interruption_before_first_row(self) -> None:
        source = cli("simulate", "--fail-at", "1")
        self.assertEqual(source.returncode, 3)
        self.assertEqual(source.stdout, "")

    def test_merged_diagnostics_are_rejected(self) -> None:
        source = cli("simulate", "--epochs", "1")
        result = cli("summarize", "--expected", "1", data=source.stderr + source.stdout)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Invalid metric at line 1", result.stderr)

    def test_invalid_arguments_return_usage_errors(self) -> None:
        cases = [
            ("simulate", "--epochs", "0"),
            ("simulate", "--delay", "-1"),
            ("simulate", "--delay", "nan"),
            ("simulate", "--delay", "inf"),
            ("simulate", "--epochs", "2", "--fail-at", "3"),
            ("summarize", "--expected", "0"),
        ]
        for args in cases:
            with self.subTest(args=args):
                result = cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    def test_nondefault_run_with_a_real_pipe(self) -> None:
        with subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(PROGRAM),
                "simulate",
                "--epochs",
                "5",
                "--delay",
                "0.01",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as source:
            result = subprocess.run(
                [sys.executable, "-B", str(PROGRAM), "summarize", "--expected", "5"],
                stdin=source.stdout,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(source.wait(timeout=30), 0)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "epochs=5 first=1.0000 last=0.2000\n")


class SummaryTests(unittest.TestCase):
    def test_accepts_windows_newlines_and_missing_final_newline(self) -> None:
        lines = iter(["epoch=1 loss=0.5000\r\n", "epoch=2 loss=0.7500"])
        self.assertEqual(summarize(lines, 2), "epochs=2 first=0.5000 last=0.7500")

    def test_single_epoch(self) -> None:
        self.assertEqual(
            summarize(["epoch=1 loss=0.0"], 1), "epochs=1 first=0.0000 last=0.0000"
        )

    def test_empty_input_is_not_a_success(self) -> None:
        with self.assertRaisesRegex(ValueError, "received 0"):
            summarize([], 100)

    def test_equal_line_counts_cannot_hide_duplicates_or_gaps(self) -> None:
        for second in (1, 3):
            with self.subTest(second=second), self.assertRaisesRegex(
                ValueError, "Expected epoch 2"
            ):
                summarize(["epoch=1 loss=1.0", f"epoch={second} loss=0.2"], 2)

    def test_extra_rows_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "received 2"):
            summarize(["epoch=1 loss=1.0", "epoch=2 loss=0.5"], 1)

    def test_invalid_values_are_rejected(self) -> None:
        for value in ("nan", "inf", "0,2", "-0.1", "0.5 extra", "9" * 400 + ".0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize([f"epoch=1 loss={value}"], 1)

    def test_parser_stops_on_first_invalid_row(self) -> None:
        def rows():
            yield "epoch=1 loss=1.0"
            yield "bad line"
            self.fail("Unexpected read after a malformed record.")

        with self.assertRaisesRegex(ValueError, "line 2"):
            summarize(rows(), 3)


if __name__ == "__main__":
    unittest.main()
