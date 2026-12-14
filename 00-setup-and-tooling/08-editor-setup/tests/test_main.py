"""Exercise the inclusive routing rule and the editor entry points."""

import json
import math
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import main

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]


class RoutingTests(unittest.TestCase):
    def test_exact_threshold_is_inclusive(self) -> None:
        self.assertTrue(main.is_urgent(0.70, 0.70))
        self.assertFalse(main.is_urgent(math.nextafter(0.70, 0), 0.70))

    def test_endpoints_are_valid(self) -> None:
        self.assertTrue(main.is_urgent(0, 0))
        self.assertTrue(main.is_urgent(1, 1))
        self.assertFalse(main.is_urgent(0, 1))

    def test_invalid_scores_and_thresholds(self) -> None:
        for value in (-0.1, 1.1, math.nan, math.inf, -math.inf, True, False):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    main.is_urgent(value, 0.7)
                with self.assertRaises(ValueError):
                    main.is_urgent(0.7, value)

    def test_empty_batch_still_checks_the_threshold(self) -> None:
        self.assertEqual(main.select_tickets({}, 0.7), [])
        with self.assertRaises(ValueError):
            main.select_tickets({}, math.nan)

    def test_selection_preserves_input_order(self) -> None:
        tickets = {"B": 0.95, "C": 0.20, "A": 0.70}
        self.assertEqual(main.select_tickets(tickets, 0.70), ["B", "A"])

    def test_raising_threshold_removes_the_tie(self) -> None:
        self.assertEqual(main.select_tickets(main.TICKETS, 0.70), ["T4", "T5"])
        self.assertEqual(main.select_tickets(main.TICKETS, 0.71), ["T5"])


class WorkspaceTests(unittest.TestCase):
    def test_project_interpreter_is_active(self) -> None:
        self.assertTrue(main.project_environment(sys.prefix, sys.base_prefix))

    def test_base_and_nested_environments_are_rejected(self) -> None:
        base = str(ROOT / "base")
        self.assertFalse(main.project_environment(base, base))
        self.assertFalse(main.project_environment(str(LAB / ".venv"), base))

    def test_wrong_interpreter_stops_before_routing(self) -> None:
        error = StringIO()
        with (
            patch.object(sys, "argv", ["main.py"]),
            patch.object(sys, "prefix", sys.base_prefix),
            redirect_stderr(error),
        ):
            self.assertEqual(main.main(), 1)
        self.assertIn("Interpreter mismatch", error.getvalue())

    def test_launch_profile_runs_from_root(self) -> None:
        config = json.loads((ROOT / ".vscode/launch.json").read_text(encoding="utf-8"))
        launch = next(
            entry
            for entry in config["configurations"]
            if entry["name"].startswith("08 |")
        )
        platform = launch["windows"] if sys.platform == "win32" else launch

        def expand(value: str) -> Path:
            return Path(value.replace("${workspaceFolder}", str(ROOT)))

        interpreter = expand(platform["python"])
        self.assertEqual(interpreter, Path(sys.executable))
        self.assertEqual(expand(launch["program"]), LAB / "main.py")
        self.assertEqual(expand(launch["cwd"]), ROOT)
        run = subprocess.run(
            [interpreter, "-B", expand(launch["program"]), *launch["args"]],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.assertIn("Urgent: T4, T5 (2/5)", run.stdout)

    def test_cli_rejects_nonfinite_threshold(self) -> None:
        run = subprocess.run(
            [sys.executable, "-B", LAB / "main.py", "--threshold", "nan"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("finite numbers", run.stderr)
        self.assertEqual(run.stdout, "")


if __name__ == "__main__":
    unittest.main()
