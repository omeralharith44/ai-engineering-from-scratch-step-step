# 08 · Editor Setup

[Phase 00](../../ROADMAP.md#phase-00) · [Run history](../../PROGRESS.md) · [Program](main.py) · [Notebook](kernel_check.ipynb)

## 1. The problem

A support backend escalates tickets with a score of at least 0.70. The script returns T4 and T5. An experiment returns only T5. Both runs finish without a Python exception.

Two checks narrow down the cause. First, identify the interpreter, kernel and code each run used. Then stop at the decision for T4 and inspect both operands. The lab uses fixed synthetic scores so a changing model cannot obscure the result.

## 2. The concept

Open the **repository root** in VS Code. Its [workspace settings](../../.vscode/settings.json) and [extension recommendations](../../.vscode/extensions.json) apply to the whole project.

| Tool | What it contributes to the investigation |
|---|---|
| Python | Selects the environment for Python tooling and script runs. |
| Pylance | Resolves imports and shows inferred types, signatures and argument errors. |
| Ruff | Reports code issues such as an unused import (`F401`) and organizes imports on explicit save. |
| Black Formatter | Formats Python files on save with a target line length of 88. |
| Python Debugger | Uses debugpy to pause a running process and inspect values. |
| Jupyter | Runs notebook cells in a selected kernel with its own memory. |
| GitLens | Shows the history of a line when investigating a changed comparison. |
| Remote - SSH | Opens a workspace on a separate machine with its own runtime. |

## 3. Under the hood

1. **Edit.** VS Code sends document changes to a language server through the Language Server Protocol (LSP). Pylance can flag `is_urgent(0.70, "0.70")` from its signature before the program runs. Ruff can flag an unused `import math` in the same file.
2. **Save.** On an explicit Python save, Ruff organizes imports and Black formats the file. For example, `return score>=threshold` becomes `return score >= threshold`. Both `>` and `>=` are legal comparisons. Formatting preserves that distinction.
3. **Run.** A terminal runs the executable named in the command. An already open shell can still refer to a different environment. The [debug configuration](../../.vscode/launch.json) and [test task](../../.vscode/tasks.json) resolve an explicit project executable.
4. **Inspect.** VS Code sends breakpoints through the Debug Adapter Protocol (DAP). When the condition matches, debugpy pauses Python before the line executes. The selected stack frame supplies the values for Variables and Watch.
5. **Replay.** A notebook kernel can keep an older imported function in memory. Restarting it and running all cells from the top reloads the saved code.

## 4. Mathematics

Let `s` be the ticket score and `t` the minimum score, each in the closed interval [0, 1]. The decision contributes 1 to the urgent count when `s >= t` and 0 otherwise. The scores are example inputs. A score of 0.70 carries no claim about calibrated probabilities.

| Ticket | Score | At least 0.70 | Greater than 0.70 |
|---|---:|---:|---:|
| T1 | 0.20 | 0 | 0 |
| T2 | 0.55 | 0 | 0 |
| T3 | 0.68 | 0 | 0 |
| T4 | 0.70 | 1 | 0 |
| T5 | 0.93 | 1 | 1 |

For the inclusive rule, `0 + 0 + 0 + 1 + 1 = 2`, or `2 / 5 = 40%`. The strict comparison gives `1 / 5 = 20%`. One operator changes the fraction by 20 percentage points in this batch. Raising the inclusive threshold to 0.71 also selects only T5. The IDs alone cannot distinguish these two causes.

## 5. Visualization

```mermaid
flowchart TD
    A["Editor buffer"] -->|LSP| B["Pylance types and Ruff diagnostics"]
    A -->|Save| C["Ruff import sorting and Black formatting"]
    C --> D["Saved main.py"]
    D --> E["Terminal or debugpy with project Python"]
    D -->|Fresh import| F["Notebook with separately selected kernel"]
    E --> G["Inspect score and threshold for T4"]
    F --> G
    G --> H["Compare the result with the boundary test"]
```

## 6. Build from scratch

The [script](main.py) needs only the Python standard library. It verifies the environment, validates each numeric input, compares the score with the threshold and collects matching IDs in input order.

```python
def is_urgent(score: float, threshold: float) -> bool:
    check_unit_interval(score)
    check_unit_interval(threshold)
    return score >= threshold
```

The [notebook](kernel_check.ipynb) imports the same function indirectly through `select_tickets`. The [routing tests](tests/test_main.py) set the expected IDs independently, so a mistake shared by the two entry points can still be detected.

## 7. Code explanation

- `Path(__file__).resolve().parents[2]` finds the repository from the script location. A terminal started in a different directory still checks the same environment.
- `sys.prefix` identifies the active Python environment. `sys.base_prefix` points to the base installation. Different values indicate a virtual environment. Comparing the active path with the repository `.venv` also detects a nested environment from a previous lab.
- `argparse` converts the command-line text to `float`. Python type annotations help tools like Pylance. Unlike a Java compiler checking a call to a method with a `double` parameter, the Python runtime does not enforce an annotation automatically.
- `check_unit_interval` rejects booleans explicitly because `bool` is a subclass of `int`. The interval test also rejects infinities and NaN. An empty batch still validates its threshold.
- `tickets.items()` yields key-value pairs in insertion order, similar to iterating a Java `LinkedHashMap`. For `n` tickets and `k` selected IDs, selection takes `O(n)` time and `O(k)` result space with constant extra working space.
- The [boundary test](tests/test_main.py) checks both 0.70 and the nearest representable float below it. The data and threshold here use the same literal for the tie. Two computed floats that display as 0.70 can have different underlying values.

## 8. Execution

### Start the isolated editor

Use PowerShell from the repository root after [creating the environment](../../README.md#quick-start). VS Code and its `code.cmd` command must be available. The helper stores its editor data and extensions under the ignored `.venv/editor-lab` directory. Recreating the environment also removes that local editor state.

```powershell
$lab = '.\00-setup-and-tooling\08-editor-setup'
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r "$lab\requirements.txt"
& "$lab\open-editor.ps1" -Install -Check
& "$lab\open-editor.ps1"
```

The [launcher](open-editor.ps1) installs missing recommendations only when given `-Install`. The `-Check` option verifies all eight extension IDs and exits before opening a window. Opening the repository normally uses the regular VS Code profile and the same workspace settings.

Review the files before granting Workspace Trust. Restricted Mode can limit tasks, extensions and debugging. The workspace points new selections to `.venv`. If a previous selection persists, use **Ctrl+Shift+P → Python: Select Interpreter** and select `.venv\Scripts\python.exe` at the root. Open a new terminal with **Terminal → New Terminal**. Manual save with **Ctrl+S** makes the point at which the file changes explicit. The lab leaves the user's auto-save preference intact.

### Compare two runs

```powershell
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --threshold 0.71
```

```text
Interpreter: project .venv
Threshold: 0.7 | T4 urgent: True
Urgent: T4, T5 (2/5)
Interpreter: project .venv
Threshold: 0.71 | T4 urgent: False
Urgent: T5 (1/5)
```

A different interpreter produces `Interpreter mismatch. Select the repository .venv.` and exit code 1. An invalid threshold such as 1.5 produces an argument error and exit code 2.

### Inspect the decision

1. Open `main.py`. Right-click the gutter beside `return score >= threshold`, choose **Add Conditional Breakpoint**, and enter `score == 0.70`. **F9** toggles a regular breakpoint.
2. Select **08 | Inspect the ticket threshold** in Run and Debug. Press **F5**. The fixed program path keeps the launch target stable even with a test file open.
3. Add `(score, threshold, score >= threshold)` to Watch. The observed tuple is `(0.7, 0.7, True)`. Move to the caller frame to see the ticket ID. **F10** steps over and **F11** steps into a call. **F5** continues and **Shift+F5** stops.
4. In the notebook, use **Select Kernel** to choose the same project environment separately. Restart the kernel and run all cells. The [kernel test](tests/test_kernel.py) repeats this in a clean local process without writing outputs to the notebook.

```text
Kernel: project .venv
0.70 -> T4, T5
0.71 -> T5
```

### Verify the code

```powershell
& $python -B -m black --check --no-cache "$lab\main.py" "$lab\tests"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m pip check
```

**Tasks: Run Task → 08 | Run ticket checks** runs the same test suite. With the [dependencies](requirements.txt) installed, all 12 tests run. Without Jupyter the kernel test is skipped. A temporary in-memory replacement of the predicate with strict greater-than selected only T5 and failed the equality test. Restoring the inclusive predicate passed it.

## 9. Production approach

Keep formatting, linting and behavior checks separate in continuous integration. Flags such as `black --check` let the build detect drift without rewriting source files. Pin the Python tools, review editor upgrades and check the same boundary in the Java caller and Python service. Include the threshold and rule version in operational logs while keeping ticket contents private.

The workspace uses the current Ruff lint switch and leaves automatic saving and Git synchronization to individual preferences. Python rulers at 88 and 120 columns guide editing. Scrolling notebook outputs and a larger terminal history help read long runs. Cursor and Windsurf offer integrated AI editing. Neovim supports a configurable keyboard-driven workflow. Check extension compatibility, notebook support and code-sharing policies before choosing an editor.

## 10. Real-world applications

For a remote GPU project, **Remote-SSH: Connect to Host** opens an authorized host in a separate window. VS Code uses a server on that machine. Its terminal, workspace files and Python interpreter are remote. Select the remote environment there and verify the notebook kernel again. A local Windows environment does not transfer to the host. Keep credentials outside the repository. This lab used local processes only.

When a model update changes the escalation count, inspect the raw score, threshold, comparator and runtime together. A Java backend and Python worker can report the same rounded score while taking different branches. A repeatable boundary test makes that difference visible.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/editor-setup) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/08-editor-setup) · [VS Code CLI](https://code.visualstudio.com/docs/configure/command-line) · [Python settings](https://code.visualstudio.com/docs/python/settings-reference) · [Environments](https://code.visualstudio.com/docs/python/environments) · [Debugging](https://code.visualstudio.com/docs/python/debugging) · [Workspace Trust](https://code.visualstudio.com/docs/editing/workspaces/workspace-trust) · [Remote SSH](https://code.visualstudio.com/docs/remote/ssh)

[Previous · Docker for AI](../07-docker-for-ai/README.md) · [Next · Data Management](../09-data-management/README.md)
