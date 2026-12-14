"""Check retrieval behavior, command-line diagnostics and optional backends."""

import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path

from compare import check_numpy, check_torch
from geometry import cosine, dot, matvec
from main import EXPAND, INCIDENT_A, QUERY, WEIGHTS, scores

SCRIPT = Path(__file__).resolve().parents[1] / "main.py"


class RetrievalTests(unittest.TestCase):
    def test_ranking_changes_with_the_metric(self) -> None:
        archive = {"A": INCIDENT_A, "B": (10, 0)}
        self.assertEqual(scores(QUERY, archive, dot), {"A": 25, "B": 30})
        self.assertEqual(scores(QUERY, archive, cosine), {"A": 1, "B": 0.6})

    def test_shortening_a_candidate_only_changes_the_raw_score(self) -> None:
        archive = {"B": (2, 0)}
        self.assertEqual(scores(QUERY, archive, dot)["B"], 6)
        self.assertEqual(scores(QUERY, archive, cosine)["B"], 0.6)

    def test_swapped_features_preserve_shape_but_flip_the_gap(self) -> None:
        swapped = tuple(reversed(QUERY))
        self.assertEqual(matvec(WEIGHTS, matvec(EXPAND, swapped)), (7, 1))
        self.assertEqual(matvec(WEIGHTS, matvec(EXPAND, QUERY)), (7, -1))

    def test_cli_runs_without_third_party_packages(self) -> None:
        run = subprocess.run(
            [sys.executable, "-B", "-S", str(SCRIPT)],
            text=True,
            capture_output=True,
            check=True,
            timeout=20,
        )
        self.assertIn("Dot | A=25.0000 B=30.0000 | first=B", run.stdout)
        self.assertIn("Cosine | A=1.0000 B=0.6000 | first=A", run.stdout)
        self.assertIn("residual dot B=0.000000", run.stdout)

    def test_cli_rejects_undefined_direction(self) -> None:
        run = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--archive-retries", "0"],
            text=True,
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("positive retry count", run.stderr)

    @unittest.skipUnless(find_spec("numpy"), "NumPy comparison is optional")
    def test_numpy_agrees_on_numeric_results_and_subspace(self) -> None:
        with redirect_stdout(StringIO()):
            check_numpy()

    @unittest.skipUnless(find_spec("torch"), "PyTorch comparison is optional")
    def test_torch_agrees_on_layer_and_gradient(self) -> None:
        with redirect_stdout(StringIO()):
            check_torch()
