"""Compare the ticket filter in two isolated Python environments."""

import json
import os
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

LAB = Path(__file__).resolve().parent
PROFILES = ("legacy", "modern")


@dataclass(frozen=True)
class Report:
    profile: str
    python: Path
    module: Path
    version: str
    old_status: str
    selected: tuple[str, ...]


def expected_version(profile: str) -> str:
    """Each comparison profile declares one exact NumPy pin."""
    with (LAB / "pyproject.toml").open("rb") as source:
        extras = tomllib.load(source)["project"]["optional-dependencies"]
    (pin,) = extras[profile]
    if not pin.startswith("numpy=="):
        raise ValueError(f"Expected an exact NumPy pin for {profile}.")
    return pin.removeprefix("numpy==")


def inspect_environment(profile: str) -> Report:
    if profile not in PROFILES:
        raise ValueError("Unknown environment profile.")
    environment = LAB / profile / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise FileNotFoundError(f"Missing {profile} interpreter. Run setup.ps1 first.")

    result = subprocess.run(
        [str(python), "-I", "-B", str(LAB / "probe.py")],
        check=True, stdout=subprocess.PIPE, text=True, timeout=60,
    )
    data = json.loads(result.stdout)
    if (
        not data["is_venv"]
        or Path(data["prefix"]) != environment
        or Path(data["python"]) != python
    ):
        raise RuntimeError(f"{profile} did not use the expected virtual environment.")
    module = Path(data["module"])
    if not module.is_relative_to(environment.resolve()):
        raise RuntimeError(f"{profile} imported NumPy from outside its environment.")
    if data["version"] != expected_version(profile):
        raise RuntimeError(f"{profile} does not match its pin in pyproject.toml.")

    return Report(
        profile, python.relative_to(LAB), module.relative_to(LAB),
        data["version"], data["old_status"], tuple(data["selected"]),
    )


def main() -> None:
    legacy, modern = (inspect_environment(name) for name in PROFILES)
    for report in (legacy, modern):
        print(f"{report.profile} | NumPy {report.version}")
        print(f"  Python: {report.python.as_posix()}")
        print(f"  NumPy:  {report.module.as_posix()}")
        print(f"  np.in1d: {report.old_status}")
        print(f"  np.isin: {', '.join(report.selected)}")

    if legacy.selected != modern.selected:
        raise RuntimeError("The two environments selected different tickets.")
    print("PASS | Both environments agree with the Python baseline.")


if __name__ == "__main__":
    main()
