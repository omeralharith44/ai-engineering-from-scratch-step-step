"""Verify a clean notebook run without persisting kernel metadata."""

import asyncio
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
TOOLS = ("nbformat", "nbclient", "ipykernel")


class KernelTests(unittest.TestCase):
    @unittest.skipUnless(
        all(find_spec(name) for name in TOOLS),
        "Install the lesson requirements for Jupyter.",
    )
    def test_fresh_kernel_matches_script(self) -> None:
        import nbformat
        from nbclient import NotebookClient

        notebook = nbformat.read(LAB / "kernel_check.ipynb", as_version=4)
        nbformat.validate(notebook)
        with TemporaryDirectory(dir=LAB) as directory:
            temp = Path(directory)
            settings = {
                "JUPYTER_PATH": str(Path(sys.prefix) / "share" / "jupyter"),
                "JUPYTER_CONFIG_DIR": str(temp / "config"),
                "JUPYTER_DATA_DIR": str(temp / "data"),
                "JUPYTER_RUNTIME_DIR": str(temp / "runtime"),
                "IPYTHONDIR": str(temp / "ipython"),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            client = NotebookClient(
                notebook, kernel_name="python3", timeout=90, record_timing=False
            )
            with (
                patch.dict(os.environ, settings),
                asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner,
            ):
                runner.run(
                    client.async_execute(cwd=str(LAB), transport_encryption="auto")
                )

        output = "".join(
            item.get("text", "")
            for cell in notebook.cells
            if cell.cell_type == "code"
            for item in cell.outputs
        )
        self.assertEqual(
            output.splitlines(),
            ["Kernel: project .venv", "0.70 -> T4, T5", "0.71 -> T5"],
        )


if __name__ == "__main__":
    unittest.main()
