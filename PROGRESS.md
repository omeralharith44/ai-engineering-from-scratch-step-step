# Lab results | AI Engineering from Scratch

[Overview](README.md) · [Roadmap](ROADMAP.md) · [Latest lab](00-setup-and-tooling/05-jupyter-notebooks/README.md)

## Current position

**Phase 00 · Setup & Tooling** has 5 of 13 labs complete. Overall progress is 5 of 542 lessons and 0 of 20 phases.

- **Current** · 05 · Jupyter Notebooks. The last experiment verified a fresh run, reproduced a stale count and compared two counting implementations.
- **Next** · 06 · Python Environments. Start with the [reference lesson](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/06-python-environments) and the corresponding course page.
- **Verification** · 59 automated tests have passed across the five labs, including 11 in the notebook lab. No local execution blockers remain. The API experiment uses a simulated model. Cloud GPU and live provider paths remain untested.

| Remaining lessons | Phase 00 topics in order |
|---|---|
| 06–08 | Python Environments, Docker for AI, Editor Setup |
| 09–13 | Data Management, Terminal & Shell, Linux for AI, Debugging & Profiling, Python for AI Engineering |

The phase exam is due after Lesson 13. Follow the [roadmap](ROADMAP.md) for subsequent phases.

## Reproducing the runs

Run the commands in each section from the project root in Windows PowerShell after the [initial setup](README.md#quick-start). Each lab README lists its dependencies. Set the interpreter once in the shell.

```powershell
$python = '.\.venv\Scripts\python.exe'
```

The reference run used Python 3.14.7, pip 26.2.1, PowerShell 7.7.0 and Git for Windows 2.55.0. Explicit interpreter paths avoid WindowsApps alias issues. The project environment contained NumPy 2.5.5 and PyTorch 2.15.0+cpu. PyTorch used the CPU, and OpenCL ran on integrated Intel graphics. No system configuration changes were required.

## Lab history

### [00/01 · Dev Environment](00-setup-and-tooling/01-dev-environment/README.md)

```powershell
$lab = '.\00-setup-and-tooling\01-dev-environment'
& $python "$lab\main.py"
& $python "$lab\main.py" --compare
& $python -m unittest discover -s $lab -v
```

- The course index and local reference agreed on 20 phases and 542 lessons. The initial workspace separated the project environment, phase folders and empty exam directories from the reference.
- The upstream beginner checks passed 2/2 from the reference root, both with and without `--show-later`. The base interpreter failed the deliberate NumPy import comparison with exit code 1. The project interpreter succeeded with exit code 0.
- Python, NumPy and CPU PyTorch returned 14, 14 and 14.0. Both application modes, all 12 [tests](00-setup-and-tooling/01-dev-environment/tests/test_main.py) and the dependency check passed with exit code 0.

### [00/02 · Git & Collaboration](00-setup-and-tooling/02-git-and-collaboration/README.md)

```powershell
$lab = '.\00-setup-and-tooling\02-git-and-collaboration'
& $python "$lab\main.py"
& $python -m unittest discover -s $lab -v
```

- Read-only history inspection identified the reference lesson's introduction and revision. The local lab creates an author, reviewer and shared bare repository in a separate ignored directory. Git transfers stay on the local filesystem. A restricted subprocess initially exited with code 128. The rerun with local Git execution available passed.
- The staged snapshot preserved `MM threshold.txt`. The cached diff showed 0.50 changing to 0.70. The working diff showed 0.70 changing to 0.90. Retain the existing snapshots under `runs/`.
- The reviewer received `my-progress` at 0.70. Only the author held `experiment/strict` at 0.90. All three `main` references agreed after the merge, push and pull. The ignore rules excluded all four sample checkpoint formats.
- The application and all 10 [tests](00-setup-and-tooling/02-git-and-collaboration/tests/test_lab.py) passed with exit code 0.

### [00/03 · GPU Setup & Cloud](00-setup-and-tooling/03-gpu-setup-and-cloud/README.md)

```powershell
$lab = '.\00-setup-and-tooling\03-gpu-setup-and-cloud'
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --opencl
& $python -B -m unittest discover -s $lab -v
```

- Windows detected Intel Iris Xe. The reference GPU check ran with `-I -B` and exited with code 0. CUDA, MPS and PyTorch XPU were unavailable. Two runs of the course's 5000 × 5000 CPU example took 1.202 and 1.178 seconds.
- With PyOpenCL installed inside the project environment, PyTorch on CPU and OpenCL on GPU produced matching elements at sizes 128, 512 and 1024. At size 1024 the median of seven measurements was 11.921 ms on CPU, 20.685 ms for the GPU kernel and 25.435 ms including GPU transfers.
- Both application modes, all 12 [tests](00-setup-and-tooling/03-gpu-setup-and-cloud/tests/test_compute.py) and the dependency check passed with exit code 0. The [notebook](00-setup-and-tooling/03-gpu-setup-and-cloud/colab_gpu.ipynb) ran locally on CPU only.

### [00/04 · APIs & Keys](00-setup-and-tooling/04-apis-and-keys/README.md)

```powershell
$lab = '.\00-setup-and-tooling\04-apis-and-keys'
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
& $python -m pip check
```

- Compared the course page, reference Python and TypeScript clients and troubleshooting notes. Built a local HTTP server, an explicit HTTP client and an SDK adapter. Direct dependencies are pinned in [requirements.txt](00-setup-and-tooling/04-apis-and-keys/requirements.txt).
- Both clients returned `Urgent` and `end_turn` with 12 input and 2 output tokens per simulated request. Deliberate failure cases returned 400, 401, 403 and 429. A one-token budget produced `Urg` with `max_tokens`. The router sent that result to manual review.
- A rejected request initially caused an intermittent connection abort on Windows. Reading the bounded body before returning an authentication error fixed the issue. Configuration errors omit submitted values. Git ignores `.env` and allows the dummy `.env.example`.
- The application, all 14 [tests](00-setup-and-tooling/04-apis-and-keys/tests/test_api.py) and the dependency check passed with exit code 0. No external model requests were made.

### [00/05 · Jupyter Notebooks](00-setup-and-tooling/05-jupyter-notebooks/README.md)

```powershell
$lab = '.\00-setup-and-tooling\05-jupyter-notebooks'
& $python -B "$lab\main.py"
& $python -m pip install -r "$lab\requirements.txt"
& $python -B -m unittest discover -s $lab -v
& $python -m pip check
```

- Reviewed the course page, phase instructions, lesson text, Python reference and troubleshooting template. The reference lesson contains no tests. The local lab uses the five scores from the Git example and a new [CSV](00-setup-and-tooling/05-jupyter-notebooks/tickets.csv).
- Installed JupyterLab, the Python kernel and plotting packages in the project environment. The loopback JupyterLab page and notebook endpoint both returned HTTP 200. The server shut down with exit code 0.
- Executed all 14 code cells in the [notebook](00-setup-and-tooling/05-jupyter-notebooks/ticket_routing.ipynb) from a fresh kernel. The HTML table and [inline chart](00-setup-and-tooling/05-jupyter-notebooks/outputs/thresholds.png) rendered. The script and notebook returned counts of 4, 2 and 1 at thresholds 0.50, 0.70 and 0.90.
- A separate kernel replayed A → B → D → C and printed 2 at 0.90. Recomputing B or calling `queue_report` returned the correct count of 1. This distinguishes stored output, live state and reproducible source.
- At 100,000 scores the benchmark counted 40,000 qualifying entries with each implementation. Python averaged 2.90 ms per loop and NumPy 18.9 µs in one run. The array payload occupied 800,000 bytes.
- The script, 9 [unit tests](00-setup-and-tooling/05-jupyter-notebooks/tests/test_main.py), 2 [kernel tests](00-setup-and-tooling/05-jupyter-notebooks/tests/test_notebook.py) and dependency check passed with exit code 0. No cloud resources were used.
