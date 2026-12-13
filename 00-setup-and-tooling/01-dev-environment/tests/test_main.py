"""Run unittest discovery from the lesson directory or set it as the start directory."""

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main


class CalculationTests(unittest.TestCase):
    def test_lesson_sample(self) -> None:
        self.assertEqual(main.self_dot((1, 2, 3)), 14)

    def test_empty_input(self) -> None:
        self.assertEqual(main.self_dot([]), 0)

    def test_negative_and_zero(self) -> None:
        self.assertEqual(main.self_dot([-3, 0, 4]), 25)

    def test_python_integer_does_not_wrap_at_64_bits(self) -> None:
        self.assertEqual(main.self_dot([2**40]), 2**80)


class EnvironmentTests(unittest.TestCase):
    def test_python_version_boundary(self) -> None:
        self.assertFalse(main.supported_python((3, 9)))
        self.assertFalse(main.supported_python((3, 10)))
        self.assertTrue(main.supported_python((3, 11)))
        self.assertTrue(main.supported_python((3, 14)))

    def test_distinguish_base_project_and_other_venvs(self) -> None:
        base = Path("base-python")
        self.assertFalse(main.in_project_env(base, base))
        self.assertFalse(main.in_project_env(Path("another-venv"), base))
        self.assertTrue(main.in_project_env(main.PROJECT_ENV, base))

    def test_git_version_strips_whitespace(self) -> None:
        output = subprocess.CompletedProcess(["git", "--version"], 0, "git version 2.55\n")
        with patch("main.subprocess.run", return_value=output):
            self.assertEqual(main.git_version(), "git version 2.55")

    def test_reject_unexpected_git_output(self) -> None:
        output = subprocess.CompletedProcess(["git", "--version"], 0, "")
        with patch("main.subprocess.run", return_value=output):
            with self.assertRaises(ValueError):
                main.git_version()


class CommandTests(unittest.TestCase):
    def run_command(self, *args: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with (
            patch.object(sys, "argv", ["main.py", *args]),
            patch("main.in_project_env", return_value=True),
            redirect_stdout(buffer),
        ):
            status = main.main()
        return status, buffer.getvalue()

    def test_unavailable_git_fails_clearly(self) -> None:
        errors = (
            FileNotFoundError("git"),
            subprocess.TimeoutExpired("git", 5),
            subprocess.CalledProcessError(1, "git"),
        )
        for error in errors:
            with self.subTest(error=error), patch("main.git_version", side_effect=error):
                status, message = self.run_command()
                self.assertEqual(status, 1)
                self.assertIn("[FAIL] Check git", message)

    def test_default_skips_third_party_imports(self) -> None:
        with patch("main.git_version", return_value="git version 2"), patch(
            "main.compare_sample"
        ) as compare:
            status, message = self.run_command()
            self.assertEqual(status, 0)
            self.assertIn("-> 14", message)
            compare.assert_not_called()

    def test_missing_library_fails_only_when_requested(self) -> None:
        with patch("main.git_version", return_value="git version 2"), patch(
            "main.compare_sample", side_effect=ModuleNotFoundError("numpy")
        ):
            status, message = self.run_command("--compare")
            self.assertEqual(status, 1)
            self.assertIn("numpy", message)

    def test_detect_mismatched_result(self) -> None:
        with patch("main.git_version", return_value="git version 2"), patch(
            "main.compare_sample", return_value=False
        ):
            status, message = self.run_command("--compare")
            self.assertEqual(status, 1)
            self.assertIn("disagree", message)
