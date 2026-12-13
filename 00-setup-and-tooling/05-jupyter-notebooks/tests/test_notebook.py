"""Replay the notebook in fresh Python kernels without saving execution state."""

import asyncio
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode

LAB = Path(__file__).resolve().parents[1]


def read_notebook() -> NotebookNode:
    book = nbformat.read(LAB / "ticket_routing.ipynb", as_version=4)
    nbformat.validate(book)
    return book


def run_in_kernel(book: NotebookNode) -> None:
    """Keep Jupyter runtime files and plotting caches local to the test."""
    with TemporaryDirectory(dir=LAB) as directory:
        settings = {
            "JUPYTER_PATH": str(Path(sys.prefix) / "share" / "jupyter"),
            "JUPYTER_CONFIG_DIR": str(Path(directory) / "config"),
            "JUPYTER_DATA_DIR": str(Path(directory) / "data"),
            "JUPYTER_RUNTIME_DIR": str(Path(directory) / "runtime"),
            "IPYTHONDIR": str(Path(directory) / "ipython"),
            "MPLCONFIGDIR": str(Path(directory) / "matplotlib"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with patch.dict(os.environ, settings):
            client = NotebookClient(book, kernel_name="python3", timeout=90, record_timing=False)
            # A local selector loop supports ZeroMQ on Windows without a global policy change.
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                runner.run(client.async_execute(cwd=str(LAB), transport_encryption="auto"))


def text_output(cell: NotebookNode) -> str:
    return "".join(output.get("text", "") for output in cell.outputs).strip()


class NotebookTests(unittest.TestCase):
    def test_fresh_run_has_expected_results_table_and_chart(self) -> None:
        book = read_notebook()
        run_in_kernel(book)
        cells = {cell.id: cell for cell in book.cells if cell.cell_type == "code"}
        self.assertTrue(all(cell.execution_count is not None for cell in cells.values()))
        self.assertEqual(text_output(cells["report"]), "Threshold 0.70 | 2 urgent")
        self.assertEqual(text_output(cells["fixed"]), "Threshold 0.90 | 1 urgent")
        self.assertIn("Urgent counts = [4, 2, 1]", text_output(cells["sweep"]))
        self.assertIn("40,000 urgent out of 100,000", text_output(cells["workload"]))
        for name, mime in [("tickets", "text/html"), ("chart", "image/png")]:
            self.assertTrue(any(mime in o.get("data", {}) for o in cells[name].outputs))

    def test_reordered_cells_reproduce_stale_count_then_recover(self) -> None:
        # A, B, D, C prints a new threshold with B's old count. Repeating B repairs it.
        sources = {cell.id: cell.source for cell in read_notebook().cells}
        order = [
            "imports", "tickets", "set-baseline", "count",
            "set-strict", "report", "fixed", "count", "report",
        ]
        replay = nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell(sources[name]) for name in order]
        )
        run_in_kernel(replay)
        self.assertEqual(text_output(replay.cells[5]), "Threshold 0.90 | 2 urgent")
        self.assertEqual(text_output(replay.cells[6]), "Threshold 0.90 | 1 urgent")
        self.assertEqual(text_output(replay.cells[8]), "Threshold 0.90 | 1 urgent")


if __name__ == "__main__":
    unittest.main()
