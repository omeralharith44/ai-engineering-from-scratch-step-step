"""Check the threshold logic and the actual Git objects in an isolated run."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main


class RoutingTests(unittest.TestCase):
    def test_includes_score_exactly_at_threshold(self) -> None:
        self.assertEqual(main.urgent_count(0.70), 2)
        self.assertEqual(main.urgent_count(0.71), 1)

    def test_boundary_thresholds(self) -> None:
        self.assertEqual(main.urgent_count(0), len(main.SCORES))
        self.assertEqual(main.urgent_count(1), 0)

    def test_invalid_thresholds(self) -> None:
        for value in (-0.01, 1.01, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                main.urgent_count(value)


class CollaborationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        main.RUNS.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix="tests-", dir=main.RUNS)
        cls.addClassCleanup(temp.cleanup)
        output = io.StringIO()
        with patch.object(main, "RUNS", Path(temp.name)), redirect_stdout(output):
            lab = main.run_lab()
        cls.trace = output.getvalue()
        cls.author = lab / "author"
        cls.reviewer = lab / "reviewer"
        cls.origin = lab / "origin.git"

    def test_staged_and_unstaged_edits(self) -> None:
        self.assertIn("MM threshold.txt", self.trace)
        self.assertIn("After commit:  M threshold.txt", self.trace)
        self.assertEqual(main.read_threshold(self.author, "my-progress"), 0.70)
        self.assertEqual(main.read_threshold(self.author, "experiment/strict"), 0.90)

    def test_fetch_left_main_unchanged(self) -> None:
        self.assertIn("After fetch: main=0.50, origin/my-progress=0.70", self.trace)

    def test_strict_trial_only_exists_locally(self) -> None:
        branches = main.git(self.origin, "for-each-ref", "--format=%(refname:short)", "refs/heads")
        self.assertEqual(set(branches.splitlines()), {"main", "my-progress"})
        self.assertEqual(main.git(self.author, "rev-list", "--count", "main..experiment/strict"), "1")

    def test_merge_records_both_parents(self) -> None:
        self.assertEqual(main.read_threshold(self.author, "main^1"), 0.50)
        self.assertEqual(main.read_threshold(self.author, "main^2"), 0.70)
        self.assertEqual(main.git(self.author, "rev-parse", "main^2"),
                         main.git(self.author, "rev-parse", "my-progress"))

    def test_all_main_branches_agree_after_pull(self) -> None:
        tips = {main.git(repo, "rev-parse", "main") for repo in (self.author, self.origin, self.reviewer)}
        self.assertEqual(len(tips), 1)
        self.assertEqual(main.read_threshold(self.author, "HEAD"), 0.70)
        for copy in (self.author, self.reviewer):
            self.assertEqual(main.git(copy, "status", "--porcelain"), "")
            self.assertEqual(Path(main.git(copy, "remote", "get-url", "origin")), self.origin)

    def test_checkpoints_stay_out_of_git(self) -> None:
        for extension in ("pt", "pth", "safetensors", "ckpt"):
            name = f"demo.{extension}"
            self.assertTrue((self.author / name).exists())
            self.assertEqual(main.git(self.author, "check-ignore", name), name)
            self.assertFalse((self.reviewer / name).exists())
        tracked = main.git(self.origin, "ls-tree", "-r", "--name-only", "main")
        self.assertEqual(set(tracked.splitlines()), {".gitignore", main.SETTING})

    def test_reviewer_rejects_a_different_proposal(self) -> None:
        with patch("main.git") as command, patch("main.read_threshold", side_effect=[0.50, 0.90]):
            with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                main.review_change(self.reviewer)
            command.assert_called_once_with(self.reviewer, "fetch", "origin")
