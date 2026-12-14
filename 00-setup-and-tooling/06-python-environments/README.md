# Phase 00 · Lesson 06 | Python Environments

[Comparison](main.py) · [Ticket filter](probe.py) · [Setup](setup.ps1) · [Project metadata](pyproject.toml) · [Tests](tests/test_environments.py) · [Roadmap](../../ROADMAP.md#phase-00)

## 1 · The Problem | Same code, different API

The [notebook lab](../05-jupyter-notebooks/README.md) identified T4 and T5 as urgent at a cutoff of 0.70. A downstream service receives those IDs and retrieves the corresponding tickets in their original order.

An older filter uses `np.in1d`. It returns the expected results on one machine and raises `AttributeError` on another. Both installations can pass `pip check`. What changed?

The experiment holds the interpreter version, input and source file constant. Two virtual environments supply different versions of NumPy. [NumPy removed `in1d` in 2.4](https://numpy.org/doc/stable/release/2.4.0-notes.html#removed-numpy-in1d) after deprecating it. The replacement is `np.isin`.

## 2 · The Concept | Separate requirements from installations

| Component | Role in this lab |
|---|---|
| Python interpreter | Runs a program with a particular import search path. |
| Virtual environment | Gives each profile its own interpreter entry point and installed packages. |
| `pip` | Installs a selected distribution into the target environment and checks declared requirements. |
| `pyproject.toml` | Declares the Python range, common requirements and optional features. |
| Lockfile | Records the exact packages selected for a particular installation, with accepted artifact hashes here. |
| `uv` | Resolves each selected profile and generates a lockfile that pip can read. |

A Java analogy is running the same program with two different classpaths. A Maven POM resembles part of `pyproject.toml`. A Python virtual environment also changes the interpreter's installation prefix and package search locations. It does not isolate the operating system or GPU driver.

## 3 · Under the Hood | Trace the import

1. [setup.ps1](setup.ps1) calls the project interpreter's `venv` module to create two environments. Both use `include-system-site-packages = false`.
2. The root interpreter's pip manages each target with [`--python`](https://pip.pypa.io/en/stable/topics/python-option/). This lets the child environments omit their own copies of pip. A wheel is a built package that pip can install without compiling the library locally.
3. [main.py](main.py) launches the same [probe.py](probe.py) in two independent processes with explicit interpreter paths. `-I` excludes the user site and Python environment overrides. `-B` suppresses bytecode writes.
4. Python checks the process's loaded modules in `sys.modules` and uses its import machinery to locate NumPy when needed. Each new process starts with its own module cache.
5. The comparison verifies the interpreter, the environment prefix, the imported module location and the declared version. It checks actual filter behavior as well.

| Diagnostic | What it tells you |
|---|---|
| `sys.executable` | Which executable launched this process? |
| `sys.prefix` and `sys.base_prefix` | Is this process using a virtual environment, and which installation provides its base? |
| `np.__file__` | Which file supplied the imported module? |
| `np.__version__` | Which NumPy release is loaded? |

[Activation](https://docs.python.org/3/library/venv.html#how-venvs-work) prepends the environment's executable directory to the shell's `PATH`. Explicit interpreter paths work without activation. An existing notebook kernel continues using its own interpreter until a new kernel is selected and started.

## 4 · Mathematics | Can both requirements hold?

Let $v$ be the NumPy version selected for one installation. The two profiles each accept a single version.

- Legacy requires $v \in \{2.3.5\}$.
- Modern requires $v \in \{2.5.5\}$.
- Their intersection is empty. No single release satisfies both exact pins.

Compare versions component by component. A dry run requesting both versions produced `ResolutionImpossible` without changing the environment.

For the ticket calculation, the input is `[T1, T2, T3, T4, T5]` and the urgent IDs are `[T4, T5]`. Membership gives `[False, False, False, True, True]`. Applying this Boolean mask retains two tickets in input order.

## 5 · Visualization | Two independent module caches

```mermaid
flowchart TB
    Driver["Project Python runs main.py"]
    Driver --> A["legacy/.venv · Python 3.14.7"]
    Driver --> B["modern/.venv · Python 3.14.7"]
    A --> N1["NumPy 2.3.5"]
    B --> N2["NumPy 2.5.5"]
    N1 --> W["in1d · DeprecationWarning"]
    N2 --> E["in1d · AttributeError"]
    N1 --> X["isin · T4, T5"]
    N2 --> X
```

## 6 · Build From Scratch | Establish a baseline

The first implementation uses the standard library. It creates a set of requested IDs and walks the original sequence.

```python
def select_tickets(tickets: Sequence[str], urgent_ids: Sequence[str]) -> list[str]:
    allowed = set(urgent_ids)
    return [ticket for ticket in tickets if ticket in allowed]
```

The vectorized implementation builds a Boolean array and uses it to select the same entries.

```python
ids = np.asarray(tickets)
selected = ids[np.isin(ids, urgent_ids)].tolist()
```

## 7 · Code Explanation | Verify the result and the cause

- Converting `urgent_ids` to a set gives average constant-time membership checks. Iterating over `tickets` preserves order and repeated input IDs.
- For $n$ tickets and $m$ requested IDs, the Python baseline takes $O(n+m)$ expected time and $O(m)$ additional lookup space, plus the returned list.
- The probe isolates the lookup of the old attribute. An absent attribute is an expected observation. Unexpected errors during filtering still fail the program.
- The [tests](tests/test_environments.py) verify exact matches, repeated identifiers, empty input, agreement between locks and pins, distinct imports and real API behavior. The expected difference is specific to these versions. Two different library releases can also produce identical behavior.

## 8 · Execution | Windows PowerShell

Start at the repository root with the project [virtual environment](../../README.md#quick-start). Use standard 64-bit CPython 3.12 through 3.14 and a recent pip with `--python` support. The first setup downloads the selected NumPy wheels. The comparison and tests then run offline.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\00-setup-and-tooling\06-python-environments'
& "$lab\setup.ps1"
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
& $python -m pip check
```

### Observed output

```text
legacy | NumPy 2.3.5
  Python: legacy/.venv/Scripts/python.exe
  NumPy:  legacy/.venv/Lib/site-packages/numpy/__init__.py
  np.in1d: DeprecationWarning
  np.isin: T4, T5
modern | NumPy 2.5.5
  Python: modern/.venv/Scripts/python.exe
  NumPy:  modern/.venv/Lib/site-packages/numpy/__init__.py
  np.in1d: AttributeError
  np.isin: T4, T5
PASS | Both environments agree with the Python baseline.
```

All 11 tests passed. A repeat setup found both pinned versions already installed. Both child environments and the project environment passed their dependency checks. The root environment retained NumPy 2.5.5.

### Reproduce the resolver conflict

This optional command deliberately exits with code 1 when the modern profile is installed. It asks the resolver for a plan without installing anything.

```powershell
& $python -m pip --python "$lab\modern\.venv" --disable-pip-version-check install --dry-run --no-index numpy==2.5.5 numpy==2.3.5
```

## 9 · Production Approach | Describe, lock and test

[pyproject.toml](pyproject.toml) allows a range of NumPy releases in the shared requirement. Each comparison extra narrows the range to one release. The profiles are mutually exclusive. The optional `training` and `llm` extras show where PyTorch and the Anthropic SDK belong. They are outside the two NumPy-only locks.

[legacy.lock](legacy.lock) and [modern.lock](modern.lock) use pip's requirements syntax. Each includes one release and SHA-256 hashes for accepted distribution files. Pip verifies downloaded artifacts against this allowlist. Python version, operating system, wheel availability, drivers and input data still matter.

A **direct dependency** is one a project requests. A **transitive dependency** is brought in by another package. In the project environment, `scikit-learn → joblib → cloudpickle` is an observed dependency chain. NumPy alone adds no other runtime packages to these two locks.

### Regenerate the lockfiles only when changing dependencies

The normal setup consumes the committed locks using pip. To rebuild them, install the resolver in the project environment and select one extra per output file.

```powershell
& $python -m pip install uv==0.13.15
foreach ($profileName in 'legacy', 'modern') {
    & $python -B -m uv pip compile "$lab\pyproject.toml" --python $python --no-python-downloads --no-cache --no-header --no-annotate --generate-hashes --extra $profileName --output-file "$lab\$profileName.lock" --quiet
    if ($LASTEXITCODE) { throw "Resolution failed for $profileName." }
}
```

### Environment strategy and troubleshooting

| Situation | Action |
|---|---|
| Compatible introductory labs | Reuse the project `.venv` and keep its interpreter explicit. |
| Conflicting training or inference stacks | Give the affected phase or project its own environment and lock. This lab demonstrates the pattern inside a lesson. |
| Package appears installed but an import fails | Check the running interpreter and module file. Check the notebook kernel separately. |
| Python dependencies pass but a call fails | Exercise the actual API. `pip check` validates declared dependencies, so a removed function can go undetected. |
| Native libraries require Conda | Install available Conda packages first. Add pip-only packages last in an isolated environment and recreate it when necessary. |
| CUDA is unavailable | Check the GPU, driver support, framework build and runtime availability. A newer driver can support an older runtime. A CPU-only PyTorch build has no CUDA runtime. |

Keep virtual environments out of Git. Share the source, metadata, locks and setup instructions. Review lock changes and test from a clean environment before deploying.

## 10 · Real World Applications | Upgrade a service safely

A Java support backend can compare the ticket IDs returned by an existing Python service and its candidate replacement. Replay the same inputs in isolated environments, check ordering and duplicates, and migrate away from the deprecated API before retiring the old deployment. A green installation check alone cannot validate business behavior.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/python-environments) · [Reference script](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/06-python-environments/code/env_setup.sh) · [Python packaging](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) · [uv lock generation](https://docs.astral.sh/uv/pip/compile/) · [Conda guidance](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) · [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

[Previous · Jupyter Notebooks](../05-jupyter-notebooks/README.md) · **Next** · [07 · Docker for AI](../07-docker-for-ai/README.md)
