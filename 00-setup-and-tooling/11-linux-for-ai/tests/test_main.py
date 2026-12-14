"""Portable checks. The container exercises actual Linux ownership and traversal."""

import io
import json
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main

LAB = Path(__file__).resolve().parents[1]


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(LAB / "main.py"), *args],
        capture_output=True,
        text=True,
        timeout=20,
    )


class ModeTests(unittest.TestCase):
    def test_group_can_only_read(self) -> None:
        self.assertEqual(main.decode_mode("640"), "rw- r-- ---")

    def test_directory_traversal_changes_one_bit(self) -> None:
        self.assertEqual(main.decode_mode("400"), "r-- --- ---")
        self.assertEqual(main.decode_mode("500"), "r-x --- ---")

    def test_all_basic_modes_match_the_standard_library(self) -> None:
        for mode in range(0o1000):
            with self.subTest(mode=mode):
                actual = main.decode_mode(f"{mode:03o}").replace(" ", "")
                self.assertEqual(actual, stat.filemode(stat.S_IFREG | mode)[1:])

    def test_invalid_and_special_modes_are_out_of_scope(self) -> None:
        for mode in ("", "75", "888", "0o640", "0640", "1755", "-1", "rwx"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                main.decode_mode(mode)

    def test_mode_cli(self) -> None:
        result = cli("mode", "750")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "750 -> rwx r-x ---")

    def test_invalid_mode_reports_an_error_without_stdout(self) -> None:
        result = cli("mode", "968")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("octal", result.stderr)


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "test tickets.csv"

    def write_csv(self, rows: str) -> None:
        self.source.write_text(
            "ticket_id,summary,urgent\n" + rows, encoding="utf-8-sig", newline="\r\n"
        )

    def test_shared_dataset_totals(self) -> None:
        expected = {"tickets": 20, "urgent": 9, "routine": 11}
        self.assertEqual(main.summarize_tickets(main.SOURCE), expected)

    def test_default_path_is_independent_of_working_directory(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", str(LAB / "main.py"), "report"],
            cwd=self.source.parent,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(
            json.loads(result.stdout), {"tickets": 20, "urgent": 9, "routine": 11}
        )
        self.assertEqual(result.stderr, "")

    def test_quoted_comma_and_windows_line_endings(self) -> None:
        self.write_csv('A,"Export, including totals",0\nB,Checkout unavailable,1\n')
        result = cli("report", str(self.source))
        self.assertEqual(result.returncode, 0)
        self.assertEqual(
            json.loads(result.stdout), {"tickets": 2, "urgent": 1, "routine": 1}
        )

    def test_missing_path_has_a_distinct_exit_status(self) -> None:
        result = cli("report", str(self.source))
        self.assertEqual(result.returncode, 4)
        self.assertIn("File not found", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_permission_error_mapping(self) -> None:
        out, error = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["main.py", "report"]),
            patch.object(main, "summarize_tickets", side_effect=PermissionError),
            redirect_stdout(out),
            redirect_stderr(error),
        ):
            self.assertEqual(main.main(), 3)
        self.assertIn("Permission denied", error.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_bad_schema(self) -> None:
        self.source.write_text("key,text,label\nA,Sample,0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "columns"):
            main.summarize_tickets(self.source)

    def test_empty_table_is_rejected(self) -> None:
        self.write_csv("")
        with self.assertRaisesRegex(ValueError, "no tickets"):
            main.summarize_tickets(self.source)

    def test_bad_records_do_not_produce_a_partial_report(self) -> None:
        self.write_csv("A,Valid,0\nB,Bad label,2\n")
        result = cli("report", str(self.source))
        self.assertEqual(result.returncode, 1)
        self.assertIn("line 3", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_incomplete_or_extra_fields(self) -> None:
        for row in ("A", ",Test,0", "A,,1", "A,Test,0,extra"):
            with self.subTest(row=row):
                self.write_csv(row)
                with self.assertRaises(ValueError):
                    main.summarize_tickets(self.source)


if __name__ == "__main__":
    unittest.main()
