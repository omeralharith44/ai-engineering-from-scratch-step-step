# Phase 00 · Lesson 01 | Dev Environment

[Roadmap](../../ROADMAP.md#phase-00) · [Progress](../../PROGRESS.md) · [Program](main.py) · [Interpreter experiment](examples/import_probe.py) · [Tests](tests/test_main.py)

**Learning outcome** — Identify the interpreter running a program, find the packages it loads and verify a calculation with a known answer. This lesson follows the `beginner` route in the [official lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/dev-environment) and its [reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/01-dev-environment).

## 1 · The Problem | Same file, same version, different results

Imagine a Java service sending sales data to a Python component that predicts demand. The component runs in the editor. When you start it from PowerShell, it stops at `import numpy` before any data reaches the model.

We reproduced this failure on Omar's machine. We ran [the same file](examples/import_probe.py) twice from the same directory, changing only the interpreter path.

| Interpreter | Version | Observed result | Exit code |
|---|---|---|---|
| Base Python used to create the environment | 3.14.7 | `ModuleNotFoundError: No module named 'numpy'` | 1 |
| `.venv\Scripts\python.exe` | 3.14.7 | `np.dot(vector, vector) = 14` | 0 |

Checking the version alone would miss the difference. The useful question is **where does this process look for packages?** We left the base installation unchanged.

## 2 · The Concept | Four layers of a development environment

Think of a shared workshop where each project has its own toolbox. Choosing a Python interpreter determines which project's packages are available by default.

| Layer | Responsibility | Local example |
|---|---|---|
| System foundation | Operating system, shell, development tools and hardware drivers | Windows, PowerShell 7.7.0 and Git 2.55.0.windows.4 |
| Package managers | Resolve dependencies and install them into a selected environment | `pip 26.2.1` in the project. The course also demonstrates `uv` |
| Language runtimes and toolchains | Run or build programs | Python 3.14.7 and Node.js 24.19.0. We did not find `cargo` on PATH |
| AI libraries | Perform numerical operations and provide model-building tools | NumPy 2.5.5 and PyTorch 2.15.0+cpu |

Use these layers to narrow down failures. Python loads installed modules directly during an import. It does not run `pip` each time.

**Java connection** — The same JDK can launch two processes with different classpaths. One can load a class from a JAR while the other fails. The closest equivalent to the classpath here is the module search path, `sys.path`. A `.venv` links an interpreter to a base Python installation and provides a separate package directory. A `requirements.txt` file records installation requirements. In Java, the JDK, build tool and runtime settings share these responsibilities.

## 3 · Under the Hood | From PowerShell to an imported module

1. PowerShell resolves `python` using available commands and `PATH`. The WindowsApps alias failed in this session. We used the installed interpreter's full path and created the project environment with Python's built-in `venv` module.
2. Running `.\.venv\Scripts\python.exe` directly selects the project interpreter. `sys.executable` shows the executable running the process. No system PATH or execution policy changes were needed.
3. Python found `.venv\pyvenv.cfg`. The base installation appears in `sys.base_prefix` and the active environment appears in `sys.prefix`. Different values indicate a virtual environment. Our check also compares the active path with this project's `.venv` to catch another project's interpreter.
4. The configuration contains `include-system-site-packages = false`. During startup, `site` adds the environment's package directory to the search path. The environment shares the base standard library while isolating third-party packages by default.
5. On `import numpy`, Python first checks `sys.modules` for an already loaded module. Otherwise, import finders look for the module. For a package on disk, the path finder uses `sys.path`. Our run loaded `.venv\Lib\site-packages\numpy\__init__.py`. A local file named `numpy.py` can shadow the installed package, which is why the probe prints `np.__file__` too.

Activating with `Activate.ps1` places the environment's `Scripts` directory near the front of the current session's PATH. Calling the interpreter by path works without activation. Using `python.exe -m pip` selects the interpreter that runs the package manager. See the Python guides to [virtual environments](https://docs.python.org/3.14/library/venv.html) and [initializing sys.path](https://docs.python.org/3.14/library/sys_path_init.html).

## 4 · Mathematics | A calculation with a known answer

We used the course's numerical example to check that computation worked after the import succeeded.

Let `x = [1, 2, 3]`. A vector here is an ordered sequence of numbers. The dot product of two equal-length vectors multiplies corresponding elements and adds the products. Here both inputs are the same vector.

$$
x \cdot x = \sum_{i=1}^{n} x_i \times x_i
$$

- `x` is the vector. The dot denotes the dot product, which returns a single number.
- `n` is the number of elements, here 3. The index `i` identifies a position and `xᵢ` is the value there. The equation starts counting at 1. Python starts at `x[0]`.
- `Σ` instructs us to sum the products from the first position through position `n`.

| Position | Value | Product | Running total |
|---|---|---|---|
| 1 | 1 | 1 × 1 = 1 | 0 + 1 = 1 |
| 2 | 2 | 2 × 2 = 4 | 1 + 4 = 5 |
| 3 | 3 | 3 × 3 = 9 | 5 + 9 = **14** |

The sum of squares is 14. This check exercises data creation, computation and result retrieval. Phase 01 develops the linear algebra in more depth.

## 5 · Visualization | Where the two executions diverge

```mermaid
flowchart TD
    S["PowerShell · examples/import_probe.py"] --> B["Base Python 3.14.7"]
    S --> V["Project Python 3.14.7"]
    B --> BP["Base / Lib / site-packages"]
    V --> VP[".venv / Lib / site-packages"]
    BP --> E["ModuleNotFoundError · exit 1"]
    VP --> N["NumPy 2.5.5"]
    N --> R["1 + 4 + 9 = 14 · exit 0"]
```

## 6 · Build From Scratch | Environment checks and arithmetic

The default path in [main.py](main.py) requires only Git and the Python standard library. It checks Python, the project environment and Git before running this calculation.

```python
def self_dot(values: Sequence[int]) -> int:
    total = 0
    for value in values:
        total += value * value
    return total
```

With `--compare`, the program also asks NumPy and PyTorch to compute the same result and compares both with the manual implementation.

## 7 · Code Explanation | Engineering decisions

- `Sequence[int]` describes a sequence of integers, such as a tuple or list. Python type hints guide readers and static analysis tools. Runtime validation is separate. The return annotation `-> int` describes the expected result.
- `total = 0` gives an empty sequence a result of zero. The loop `for value in values` resembles an enhanced Java for loop. Each iteration adds the square of the current value, including negative inputs. The return statement sits outside the loop so all elements contribute.
- For bounded-size integers, one pass over `n` elements takes `O(n)` time and `O(1)` extra space. For very large Python integers, computation and storage costs grow with the number of bits.
- `supported_python` compares numeric `(major, minor)` pairs. This orders `(3, 9)` before `(3, 11)` correctly. Comparing version strings can produce the wrong order.
- `git_version` runs `git --version`. The flag `check=True` turns a nonzero exit into an exception and `timeout=5` limits the wait to five seconds. This resembles launching an external tool with Java's `ProcessBuilder`.
- The guard `if __name__ == "__main__"` lets tests import functions without starting the command-line checks. `raise SystemExit(main())` returns the exit code to PowerShell. This program uses 0 for success and 1 for a failed check.

## 8 · Execution | Local run on 12 December 2026

We ran these PowerShell commands from the learning project root on Windows.

```powershell
Set-Location -LiteralPath 'C:\Learning\ai-engineering-from-scratch-step-step'
$python = '.\.venv\Scripts\python.exe'
$lesson = '00-setup-and-tooling\01-dev-environment'
& $python "$lesson\main.py"
& $python "$lesson\main.py" --compare
& $python -m unittest discover -s $lesson -v
& $python -m pip check
```

The comparison, tests and dependency check all exited with code 0. The following excerpt records the observed output.

```text
Python 3.14.7 | C:\Learning\ai-engineering-from-scratch-step-step\.venv\Scripts\python.exe
[PASS] Project .venv
[PASS] git version 2.55.0.windows.4
Python self_dot(1, 2, 3) -> 14
NumPy 2.5.5 -> 14
PyTorch 2.15.0+cpu on cpu -> 14.0
[PASS] All three results agree.

Ran 12 tests in 0.008s
OK
No broken requirements found.
```

The [tests](tests/test_main.py) cover zeros, negative values, empty lists, large integers, Python version boundaries, the wrong virtual environment, Git failures and timeouts, missing packages and mismatched results. Mocks simulate failures. The separate `--compare` run exercises the installed libraries.

### Reproduce the interpreter experiment

Use the same working directory and variables as above. The base interpreter intentionally exited with code 1 because it could not import NumPy at the time of the experiment. The project interpreter exited with code 0.

```powershell
$basePython = 'C:\Users\omera\AppData\Roaming\uv\python\cpython-3.14.7-windows-x86_64-none\python.exe'
& $basePython -B "$lesson\examples\import_probe.py"
& $python "$lesson\examples\import_probe.py"
```

### Run the course preflight

After reviewing the reference code, we ran it from the reference root using the learning project's interpreter. The flag `-B` prevents bytecode writes and `-I` enables isolated mode. We ran the default beginner checks and then included the optional checks with `--show-later`.

```powershell
$python = 'C:\Learning\ai-engineering-from-scratch-step-step\.venv\Scripts\python.exe'
Push-Location -LiteralPath 'C:\Learning\ai-engineering-from-scratch'
try {
    & $python -B -I 'phases\00-setup-and-tooling\01-dev-environment\code\verify.py' --route beginner
    & $python -B -I 'phases\00-setup-and-tooling\01-dev-environment\code\verify.py' --route beginner --show-later
} finally {
    Pop-Location
}
```

Both checks exited with code 0. This excerpt preserves the original output.

```text
Result: 2/2 required checks passed
Ready to start Beginner course.
Next: python3 phases/01-math-foundations/01-linear-algebra-intuition/code/vectors.py
```

The official route requires Python 3.11+ and Git. Our local check also requires this project's environment. The preflight's `Next` line suggests a runnable math example. The [phase guide](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling) continues with Lesson 02, so we left the Phase 01 example for later.

## 9 · Production Approach | Repeatable environments

- NumPy used an `int64` array and `np.dot`. PyTorch used a tensor, a numerical container with a shape, data type and execution device. We selected `float32`, called `torch.dot` and extracted the scalar with `.item()`. That explains the display value `14.0`. This example is exactly representable. General floating-point workloads need appropriate tolerances. Fixed-width integers such as `int64` also have size limits, while Python integers can grow.
- `torch.cuda.is_available()` returned `False` and the installed PyTorch build reported `+cpu`. This describes the current software configuration. Lesson 03 checks the physical hardware separately.
- [requirements.txt](requirements.txt) pins the two direct dependencies. A production build should also lock transitive dependencies for the target platform, document Python and PyTorch builds, install from scratch in CI, and run a small numerical check on the target device type. `pip check` verifies declared dependency compatibility. The tensor operation tests actual execution.
- Requiring a specific `.venv` path suits this learning project. A container or managed service may use a different layout. Check the deployed interpreter, package versions and a representative operation there. Git is useful during development and may be absent from the final service image.

## 10 · Real World Applications | A Python service behind a Java backend

A Java backend might call a Python service to classify support tickets. Before accepting traffic, the service can load its model, run a fixed input and check the shape and values of the output. Missing dependencies then surface during startup. If readiness passes but classification quality remains poor, investigate the data, model and evaluation process.

**Checkpoint** — Lesson 01's beginner setup is complete. The next lesson is [02 · Git & Collaboration](../02-git-and-collaboration/). There is no lesson assignment or exam.
