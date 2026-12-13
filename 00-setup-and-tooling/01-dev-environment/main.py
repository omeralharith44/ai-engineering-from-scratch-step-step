"""Check Omar's project interpreter and verify one small calculation.

Course reference: phases/00-setup-and-tooling/01-dev-environment/docs/en.md
The default path uses only Python's standard library.
Use --compare to require matching results from NumPy and PyTorch as well.
"""

import argparse
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ENV = Path(__file__).resolve().parents[2] / ".venv"
SAMPLE = (1, 2, 3)


def self_dot(values: Sequence[int]) -> int:
    """Compute the dot product of an integer vector with itself."""
    total = 0
    for value in values:
        total += value * value
    return total


def supported_python(version: tuple[int, int]) -> bool:
    return version >= (3, 11)


def in_project_env(prefix: Path, base: Path) -> bool:
    """Reject both the base Python and a different project's virtualenv."""
    return prefix.resolve() != base.resolve() and prefix.resolve() == PROJECT_ENV


def git_version() -> str:
    result = subprocess.run(
        ["git", "--version"], capture_output=True, text=True, timeout=5, check=True
    )
    version = result.stdout.strip()
    if not version.startswith("git version "):
        raise ValueError("Unexpected output from git --version")
    return version


def compare_sample(expected: int) -> bool:
    """Check real operations, not just the presence of package metadata."""
    import numpy as np

    array = np.array(SAMPLE, dtype=np.int64)
    numpy_result = int(np.dot(array, array))
    print(f"NumPy {np.__version__} -> {numpy_result}")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tensor = torch.tensor(SAMPLE, dtype=torch.float32, device=device)
    torch_result = torch.dot(tensor, tensor).item()
    print(f"PyTorch {torch.__version__} on {tensor.device} -> {torch_result}")
    return numpy_result == expected == torch_result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Run the library checks")
    args = parser.parse_args()

    print(f"Python {platform.python_version()} | {sys.executable}")
    if not supported_python(sys.version_info[:2]):
        print("[FAIL] Python 3.11 or newer is required.")
        return 1
    if not in_project_env(Path(sys.prefix), Path(sys.base_prefix)):
        print(f"[FAIL] Run with {PROJECT_ENV / 'Scripts' / 'python.exe'}")
        return 1
    print("[PASS] Project .venv")

    try:
        print(f"[PASS] {git_version()}")
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"[FAIL] Check git --version and PATH. {error}")
        return 1

    expected = self_dot(SAMPLE)
    print(f"Python self_dot{SAMPLE} -> {expected}")
    if args.compare:
        try:
            matches = compare_sample(expected)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"[FAIL] Library check failed. {error}")
            return 1
        if not matches:
            print("[FAIL] Results disagree.")
            return 1
        print("[PASS] All three results agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
