# Phase 00 · Lesson 05 | Jupyter Notebooks

[Open the notebook](ticket_routing.ipynb) · [Python module](main.py) · [Sample CSV](tickets.csv) · [Troubleshooting](outputs/prompt-notebook-helper.md) · [Roadmap](../../ROADMAP.md#phase-00)

## 1 · The Problem | Two reports, one threshold

A support team wants the size of the urgent queue at a cutoff of 0.90. An analyst's notebook shows **two** tickets. A fresh run of the script shows **one**. Both read the same five scores and neither raises an exception.

The notebook can combine an old count with a new label. This lab reproduces that error in a real Python kernel, repairs it and compares the corrected results with a script.

## 2 · The Concept | Three parts of a notebook session

| Part | Purpose | What persists |
|---|---|---|
| Notebook file | A `.ipynb` JSON document with cells and metadata | Saved source and any outputs saved with it |
| JupyterLab | An interface for editing, running and displaying cells | The document shown in the editor |
| Kernel | A process that executes code and holds the current Python namespace | Variables and imports until the process ends or the names change |

A **Markdown cell** explains a decision, formula or result. A **code cell** sends instructions to the kernel. IPython can render a DataFrame as HTML when it is the final expression. Calling `print(tickets)` requests plain text.

JupyterLab, the Jupyter Notebook interface and VS Code's Jupyter extension can open the same file. A hosted runtime such as Colab needs its own copy of the accompanying module, CSV and dependencies. This lab runs locally.

## 3 · Under the Hood | Execution order changes the state

After the [input cells](ticket_routing.ipynb) load the CSV, four cells expose the dependency.

| Cell | Code | Effect |
|---|---|---|
| A | `threshold = 0.70` | Set the initial policy. |
| B | `urgent = count_urgent(scores, threshold)` | Compute and store the integer 2. |
| C | `print(f"Threshold {threshold:.2f} \| {urgent} urgent")` | Read two current variables without recomputing them. |
| D | `threshold = 0.90` | Reassign the threshold. The stored integer stays 2. |

The kernel receives cells in execution order. The number beside a code cell records its execution in the session. Editing a cell alone leaves the running state unchanged. Deleting a cell can leave the variables it created alive in memory.

An analogous situation in Java is keeping `int urgent = countUrgent(scores, threshold)` in a JShell session. Reassigning `threshold` does not call the method again. A notebook can also display an old output below newly edited code.

## 4 · Mathematics | Count the qualifying scores

Let $s_i$ be the score of ticket $i$ and $t$ the cutoff. Each score satisfying $s_i \ge t$ contributes one to the count. The five scores are 0.20, 0.55, 0.68, 0.70 and 0.93.

| Cutoff | Decisions in input order | Total | Share of queue |
|---:|---|---:|---:|
| 0.50 | 0 + 1 + 1 + 1 + 1 | 4 | 4 / 5 = 80% |
| 0.70 | 0 + 0 + 0 + 1 + 1 | 2 | 2 / 5 = 40% |
| 0.90 | 0 + 0 + 0 + 0 + 1 | 1 | 1 / 5 = 20% |

T4 has a score exactly equal to 0.70. It qualifies at 0.70 and drops out at 0.90. T5 remains urgent. The scores are synthetic inputs, and the percentages describe queue volume.

## 5 · Visualization | Read across a row to see one policy

![Each column is a ticket score. The urgent count falls from four to two to one.](outputs/thresholds.png)

The chart was captured directly from the notebook's inline Matplotlib output. The [execution-order test](tests/test_notebook.py) checks the two paths below.

```mermaid
flowchart LR
    A["A · threshold = 0.70"] --> B["B · urgent = 2"]
    B --> C["C · 0.70 and 2"]
    B --> D["D · threshold = 0.90"]
    D --> Old["C · 0.90 and 2 · stale"]
    D --> New["Recompute · 0.90 and 1"]
```

## 6 · Build From Scratch | Start with one Python function

[main.py](main.py) reads the scores with the standard-library CSV reader. The counting operation starts at zero and visits each score once.

```python
urgent = 0
for score in scores:
    if score >= threshold:
        urgent += 1
```

The full function validates the threshold and every score. The script accepts an empty collection as zero tickets and rejects values outside the unit interval, including NaN. The notebook imports this implementation and checks that pandas reads the same values.

## 7 · Code Explanation | Make the dependency explicit

`queue_report(scores, threshold)` calls `count_urgent` and formats the result in the same function. A call with `0.90` always uses that threshold for both the label and the calculation. The loop takes $O(n)$ time for $n$ scores and $O(1)$ additional counting space. Loading the CSV into a tuple requires $O(n)$ storage.

The following commands belong to IPython. Keep them inside notebook code cells.

| Command | How this lab uses it |
|---|---|
| `%matplotlib inline` | Display the figure below its cell. |
| `%%time` | Measure the complete policy sweep once. Put it on the first line of the cell. |
| `%timeit -n 5 -r 3` | Repeat a single counting expression in three groups of five loops. |
| `%who` | Inspect names remaining in the kernel after releasing the benchmark inputs. |

The NumPy array holds 100,000 values of type `float64`. Its data buffer takes 100,000 × 8 = 800,000 bytes. Other objects, including the Python list and the temporary Boolean mask, consume additional memory. `del` removes a name. Other references and cached outputs can keep objects alive. Close figures after use and restart the kernel when a clean process is needed.

## 8 · Execution | Reproduce both paths

Run from the repository root in Windows PowerShell. The standalone script uses the standard library. The [pinned notebook packages](requirements.txt) require Python 3.12 or newer for this NumPy version. The reference run used Python 3.14.7.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\00-setup-and-tooling\05-jupyter-notebooks'
& $python -B "$lab\main.py"
& $python -m pip install -r "$lab\requirements.txt"
& $python -B -m unittest discover -s $lab -v
& $python -m pip check
```

### Interactive use

```powershell
& $python -m jupyterlab "$lab\ticket_routing.ipynb"
```

- Select the project Python kernel. `Shift+Enter` runs the selected cell and advances. `Ctrl+Enter` runs it in place.
- `Esc` enters command mode. `A` and `B` insert above and below. `M` and `Y` switch the cell to Markdown and code. `Enter` returns to editing. `Tab` completes a name.
- After the input cells, run **A → B → C** for the baseline. Run **D → C** to display the stale count. Running **B → C** again recomputes it. The single `queue_report` call also returns the corrected value.
- Use **Kernel → Restart Kernel and Run All Cells** before sharing. Repeating all cells in an existing kernel may leave hidden variables alive. Save only the outputs intended for publication.

### Observed results

```text
Threshold 0.50 | 4 urgent
Threshold 0.70 | 2 urgent
Threshold 0.90 | 1 urgent
```

| Kernel sequence | Printed report | Interpretation |
|---|---|---|
| A → B → C | `Threshold 0.70 \| 2 urgent` | Correct baseline |
| A → B → D → C | `Threshold 0.90 \| 2 urgent` | Stale count |
| A → B → D → B → C | `Threshold 0.90 \| 1 urgent` | Correct after recomputation |

The full notebook ran in memory with all 14 code cells and 9 Markdown cells. The notebook file contains no stored cell outputs. The [unit tests](tests/test_main.py) and [kernel tests](tests/test_notebook.py) run independently of an open browser. The integration tests execute the notebook and a reordered copy in separate kernels.

## 9 · Production Approach | Measure comparable work

Both timed expressions counted **40,000 urgent tickets out of 100,000** at 0.70 using the same repeated scores. One local run measured a mean of 2.90 ms per loop for Python and 18.9 µs for NumPy. The benchmark excludes loading, conversion and validation. It compares a Python generator over a list with a vectorized comparison and count over an existing array. Results vary by hardware and load.

Keep input validation, routing logic and reports in a tested module. Use the notebook for exploration, plots and measurements. Run a clean-kernel check in automation to catch accidental dependencies on interactive state. Avoid using elapsed time as a pass condition.

## 10 · Real World Applications | Queue capacity

A support manager can use this sweep to estimate how much work reaches the urgent queue. A Spring Boot service can call a Python adapter that applies the same tested rule. Deciding which threshold serves customers best would require trusted labels and a measure of missed incidents. Queue size alone cannot answer that question.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/jupyter-notebooks) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/05-jupyter-notebooks) · [JupyterLab commands](https://jupyterlab.readthedocs.io/en/stable/user/commands.html) · [IPython magics](https://ipython.readthedocs.io/en/stable/interactive/magics.html) · [NBClient](https://nbclient.readthedocs.io/en/latest/client.html)

[Previous · APIs & Keys](../04-apis-and-keys/README.md) · **Next** · [06 · Python Environments](../06-python-environments/README.md)
