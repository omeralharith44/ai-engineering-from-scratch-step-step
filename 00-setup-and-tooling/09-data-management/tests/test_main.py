"""Check parsing, split membership, leakage, reproducibility and local storage."""

import json
import os
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from main import (
    BASELINE,
    LAB,
    SOURCE,
    WORK,
    Ticket,
    export,
    fingerprint,
    manifest,
    read_tickets,
    split_tickets,
)


class InputTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory(dir=LAB)
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "data.csv"

    def test_stream_does_not_parse_past_requested_row(self) -> None:
        self.source.write_text(
            'ticket_id,summary,urgent\nA,"Hello, team",0\nB,Invalid,2\n',
            encoding="utf-8",
        )
        reader = read_tickets(self.source)
        self.assertEqual(next(reader), Ticket("A", "Hello, team", 0))
        with self.assertRaisesRegex(ValueError, "line 3"):
            next(reader)

    def test_schema_is_required(self) -> None:
        self.source.write_text("id,text,label\nA,Test,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "columns"):
            list(read_tickets(self.source))

    def test_missing_extra_or_invalid_fields(self) -> None:
        for row in ("A", ",Test,0", "A, ,1", "A,Test,1,extra", "A,Test,true"):
            with self.subTest(row=row):
                self.source.write_text(
                    "ticket_id,summary,urgent\n" + row, encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    list(read_tickets(self.source))


class SplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = list(read_tickets(SOURCE))

    def test_default_matches_saved_ids_and_digest(self) -> None:
        groups = split_tickets(self.rows)
        self.assertEqual([len(group) for group in groups.values()], [16, 2, 2])
        saved = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(manifest(self.rows, groups, 42, True), saved)

    def test_stratification_recovers_missing_validation_label(self) -> None:
        plain = split_tickets(self.rows, stratify=False)
        self.assertEqual([row.urgent for row in plain["validation"]], [0, 0])
        grouped = split_tickets(self.rows)
        self.assertEqual(
            [sum(row.urgent for row in part) for part in grouped.values()], [7, 1, 1]
        )

    def test_alternate_percentages(self) -> None:
        groups = split_tickets(self.rows, train_pct=70, validation_pct=15)
        self.assertEqual([len(group) for group in groups.values()], [14, 3, 3])

    def test_same_seed_and_shuffled_input(self) -> None:
        reversed_rows = self.rows[::-1]
        self.assertEqual(split_tickets(reversed_rows), split_tickets(self.rows))
        self.assertEqual(fingerprint(reversed_rows), fingerprint(self.rows))

    def test_different_seed_changes_membership(self) -> None:
        self.assertNotEqual(
            set(split_tickets(self.rows, 42)["train"]),
            set(split_tickets(self.rows, 43)["train"]),
        )

    def test_fingerprint_covers_the_final_row(self) -> None:
        rows = [Ticket(f"ID{i}", "Text", 0) for i in range(101)]
        original = fingerprint(rows)
        rows[-1] = replace(rows[-1], urgent=1)
        self.assertNotEqual(fingerprint(rows), original)

    def test_duplicated_source_id_with_different_text(self) -> None:
        copied = replace(self.rows[0], summary="Different description")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            split_tickets([*self.rows, copied])

    def test_leakage_can_preserve_split_lengths(self) -> None:
        groups = split_tickets(self.rows)
        groups["test"][0] = groups["train"][0]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            manifest(self.rows, groups, 42, True)

    def test_missing_id_is_detected(self) -> None:
        groups = split_tickets(self.rows)
        groups["train"].pop()
        with self.assertRaisesRegex(ValueError, "do not match"):
            manifest(self.rows, groups, 42, True)

    def test_invalid_percentages_and_tiny_sources(self) -> None:
        for train, validation in ((-1, 10), (80, 0), (95, 5), (99, 2)):
            with self.subTest(train=train, validation=validation):
                with self.assertRaises(ValueError):
                    split_tickets(self.rows, 42, train, validation)
        for rows in ([], self.rows[:2], self.rows[:9]):
            with self.assertRaisesRegex(ValueError, "Too few"):
                split_tickets(rows)

    def test_uneven_sizes_and_rare_classes_preserve_every_row(self) -> None:
        for size in (11, 17, 23):
            for positives in range(size + 1):
                rows = [
                    Ticket(str(i), "Example", int(i < positives)) for i in range(size)
                ]
                groups = split_tickets(rows)
                self.assertCountEqual(
                    [row for part in groups.values() for row in part], rows
                )
                self.assertEqual(
                    len(groups["test"]), size - size * 80 // 100 - size // 10
                )

    def test_json_lines_round_trip_preserves_values(self) -> None:
        groups = split_tickets(self.rows)
        record = manifest(self.rows, groups, 42, True)
        with TemporaryDirectory(dir=LAB) as temp:
            folder = Path(temp)
            export(groups, record, folder)
            self.assertEqual(
                json.loads(
                    (folder / "split-manifest.json").read_text(encoding="utf-8")
                ),
                record,
            )
            for name, rows in groups.items():
                lines = (
                    (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                )
                self.assertEqual(
                    [json.loads(line) for line in lines], [asdict(row) for row in rows]
                )

    def test_verify_rejects_a_different_run(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", LAB / "main.py", "--verify", "--seed", "43"],
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("differs from the saved baseline", result.stderr)


class FormatTests(unittest.TestCase):
    def test_empty_format_export_is_rejected(self) -> None:
        from formats import compare_formats

        with self.assertRaisesRegex(ValueError, "at least one"):
            compare_formats([], WORK)

    @unittest.skipUnless(find_spec("pyarrow"), "Install PyArrow for binary formats.")
    def test_four_local_formats(self) -> None:
        from formats import compare_formats

        with TemporaryDirectory(dir=LAB) as temp:
            sizes = compare_formats(list(read_tickets(SOURCE)), Path(temp))
            self.assertEqual(set(sizes), {"csv", "jsonl", "parquet", "arrow"})
            self.assertTrue(all(size > 0 for size in sizes.values()))

    @unittest.skipUnless(find_spec("datasets"), "Install datasets for the cache check.")
    def test_hugging_face_without_network(self) -> None:
        from formats import check_local_dataset

        WORK.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=WORK) as temp, patch.dict(os.environ):
            check_local_dataset(Path(temp))


if __name__ == "__main__":
    unittest.main()
