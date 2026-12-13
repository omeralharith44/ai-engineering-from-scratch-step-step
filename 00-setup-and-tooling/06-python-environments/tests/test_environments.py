"""Exercise the standard-library baseline and both real NumPy installations."""

import unittest
from pathlib import Path
from unittest.mock import patch

from main import LAB, PROFILES, expected_version, inspect_environment
from probe import select_tickets


class TicketTests(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(select_tickets([], ["T4"]), [])
        self.assertEqual(select_tickets(["T4"], []), [])

    def test_preserves_input_order_and_repeated_tickets(self) -> None:
        tickets = ["T5", "T1", "T4", "T5"]
        self.assertEqual(select_tickets(tickets, ["T4", "T5"]), ["T5", "T4", "T5"])

    def test_repeated_filter_ids_do_not_duplicate_matches(self) -> None:
        self.assertEqual(select_tickets(["T4"], ["T4", "T4"]), ["T4"])

    def test_exact_identifiers_only(self) -> None:
        self.assertEqual(select_tickets(["T40", "t4", "T4"], ["T4"]), ["T4"])


class ConfigurationTests(unittest.TestCase):
    def test_locks_match_the_two_declared_pins(self) -> None:
        for name in PROFILES:
            with self.subTest(name=name):
                lock = (LAB / f"{name}.lock").read_text(encoding="utf-8")
                self.assertEqual(lock.split()[0], f"numpy=={expected_version(name)}")
                self.assertRegex(lock, r"--hash=sha256:[0-9a-f]{64}")
        self.assertNotEqual(expected_version("legacy"), expected_version("modern"))

    def test_unknown_profile_is_rejected_before_running_anything(self) -> None:
        with self.assertRaises(ValueError):
            inspect_environment("unknown")

    def test_missing_environment_reports_the_setup_command(self) -> None:
        with patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, r"setup\.ps1"):
                inspect_environment("legacy")


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.legacy = inspect_environment("legacy")
        cls.modern = inspect_environment("modern")

    def test_interpreters_and_imports_belong_to_separate_environments(self) -> None:
        self.assertNotEqual(self.legacy.python, self.modern.python)
        self.assertNotEqual(self.legacy.module, self.modern.module)
        for report in (self.legacy, self.modern):
            root = Path(report.profile) / ".venv"
            self.assertTrue(report.python.is_relative_to(root))
            self.assertTrue(report.module.is_relative_to(root))
            self.assertIn("site-packages", report.module.parts)
            self.assertTrue((LAB / report.module).is_file())

    def test_installed_versions_match_each_profile(self) -> None:
        self.assertEqual(self.legacy.version, "2.3.5")
        self.assertEqual(self.modern.version, "2.5.5")

    def test_old_api_warns_then_disappears(self) -> None:
        self.assertEqual(self.legacy.old_status, "DeprecationWarning")
        self.assertEqual(self.modern.old_status, "AttributeError")

    def test_replacement_returns_the_same_two_tickets(self) -> None:
        self.assertEqual(self.legacy.selected, ("T4", "T5"))
        self.assertEqual(self.modern.selected, self.legacy.selected)


if __name__ == "__main__":
    unittest.main()
