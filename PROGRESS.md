# Omar's progress in AI Engineering From Scratch

[Teaching guide](AGENTS.md) · [Full roadmap](ROADMAP.md) · [Latest lesson and execution results](00-setup-and-tooling/03-gpu-setup-and-cloud/README.md)

## Resume here

Last updated 13 December 2026, Riyadh time.

- Current phase **00 · Setup & Tooling**. We completed the explanation and local experiment for **03 · GPU Setup & Cloud**. We stopped after discussing how data transfers affect matrix multiplication time and device selection. We have not assessed Omar's understanding or started the next lesson.
- When Omar asks to continue, begin [04 · APIs & Keys](00-setup-and-tooling/04-apis-and-keys/) by reading its sources and code. When he asks for an explanation, revisit the relevant point in Lesson 03 with a different example.
- Lessons covered **3 of 13** in this phase and **3 of 542** overall. Phases completed **0 of 20**. The first exam is due after Lesson 13.
- Use English in all project files and code. Keep explanations in chat in simple Sudanese Arabic with English technical terms.

## Remaining topics

| Lessons | Phase 00 topics in order |
|---|---|
| 04 | APIs & Keys |
| 05–08 | Jupyter Notebooks, Python Environments, Docker for AI, Editor Setup |
| 09–13 | Data Management, Terminal & Shell, Linux for AI, Debugging & Profiling, Python for AI Engineering |

After the lessons, prepare the [Phase 00 exam](00-setup-and-tooling/exam/) worth 100 points. Withhold solutions until Omar attempts it. Phases 01 through 19 have yet to start. Follow the [roadmap](ROADMAP.md) for their order.

## Local environment

- The learning project root is `C:\Learning\ai-engineering-from-scratch-step-step`. Use `.\.venv\Scripts\python.exe` directly. Python 3.14.7 and pip 26.2.1 are installed. WindowsApps aliases failed in the original session. We left system PATH and configuration unchanged.
- Windows, PowerShell 7.7.0, Git 2.55.0.windows.4, Node.js 24.19.0, npx 12.2.1 and pnpm 11.25.0. The Lesson 02 lab created its repositories under `runs/`. The project root now has its own `.git` directory. Keep the lab repositories separate from the project repository.
- Intel Core i7-1255U, Intel Iris Xe with shared memory and 15.73 GiB of system-visible RAM. NumPy 2.5.5 and PyTorch 2.15.0+cpu are installed. Use the CPU for local PyTorch work. CUDA and XPU were unavailable. We verified real OpenCL execution on Intel graphics with PyOpenCL 2026.1.5.
- The initial checks did not find uv, cargo, rustc or Julia on PATH. Matplotlib and Jupyter were absent from the project environment. Install tools as lessons require them.

## Session history

### 12 December 2026 · [00/01 · Dev Environment](00-setup-and-tooling/01-dev-environment/README.md)

- Verified both project paths, read the reference instructions and index, and reviewed Lesson 01 and its code. Created a separate environment, directories for 20 phases and 542 lessons, and 20 empty exam directories. Left both pre-existing folders unchanged.
- Covered environment layers, import paths, isolation and readiness checks. Ran the official `--route beginner` check from the reference root, then repeated it with `--show-later`. Both required checks passed, 2/2, with exit code 0. The base Python interpreter failed to import NumPy with exit code 1 in a deliberate comparison. The project interpreter succeeded with code 0.
- From the learning project root, ran `.\.venv\Scripts\python.exe .\00-setup-and-tooling\01-dev-environment\main.py --compare`. The results were 14, 14 and 14.0 on CPU. The default run, comparison and `pip check` exited with code 0.
- All 12 [software tests](00-setup-and-tooling/01-dev-environment/tests/test_main.py) passed with `.\.venv\Scripts\python.exe -m unittest discover -s .\00-setup-and-tooling\01-dev-environment -v`. These results describe program behavior and do not grade Omar.

### 13 December 2026 · [00/02 · Git & Collaboration](00-setup-and-tooling/02-git-and-collaboration/README.md)

- Read the course page, `docs/en.md` and phase instructions. The reference lesson has no code, tests or outputs directories. Inspected the reference history with read-only `git log` and `git show --stat` commands. Commit `2b62eda33` introduced the lesson and `e6014b07f` updated it.
- Built a local lab with an author, reviewer and shared `origin.git`. From the learning project root, ran `.\.venv\Scripts\python.exe .\00-setup-and-tooling\02-git-and-collaboration\main.py`. The first attempt exited with code 128 because a restriction blocked a local Git for Windows subprocess. The retry with permission for local execution exited with code 0. All transfers stayed local. The lab created no GitHub fork and published nothing.
- The [pre-commit copy](00-setup-and-tooling/02-git-and-collaboration/runs/team-9y8z928p/author/) intentionally retains `MM threshold.txt`. The command `git diff --cached` showed 0.50 changing to 0.70. The command `git diff` showed 0.70 changing to 0.90. Preserve this teaching state.
- [After the merge](00-setup-and-tooling/02-git-and-collaboration/runs/team-ru7nb99c/author/), the reviewer received `my-progress` with 0.70. Only the author held `experiment/strict` with 0.90. Local fetch, merge, push and pull operations brought all three `main` references to `581ba18`. We added ignore rules for model checkpoints and lab directories, then verified that all four sample checkpoint files were excluded.
- All 10 [software tests](00-setup-and-tooling/02-git-and-collaboration/tests/test_lab.py) passed with exit code 0 from the project root using `.\.venv\Scripts\python.exe -m unittest discover -s .\00-setup-and-tooling\02-git-and-collaboration -v`. No homework or learner exam was assigned.

### 13 December 2026 · [00/03 · GPU Setup & Cloud](00-setup-and-tooling/03-gpu-setup-and-cloud/README.md)

- Read the website, lesson file, reference implementation and phase instructions. The Windows `Get-CimInstance` check found Intel Iris Xe with driver `32.0.101.7088`. We did not find `nvidia-smi` on PATH. The reference `gpu_check.py` script ran under the project interpreter with `-I -B`, exited with code 0 and found neither CUDA nor MPS. Two runs of the website's 5000 × 5000 CPU example took 1.202 and 1.178 seconds.
- Installed PyOpenCL and its dependencies inside `.venv`. From the learning project root, ran `.\.venv\Scripts\python.exe -B .\00-setup-and-tooling\03-gpu-setup-and-cloud\main.py` and repeated it with `--opencl`. Both exited with code 0. Covered manual multiplication, parallelism, synchronization, FP16 memory estimates and when cloud resources might help.
- PyTorch on CPU and OpenCL on GPU produced exactly matching output elements at sizes 128, 512 and 1024. At size 1024, the median of seven measurements was 11.921 ms on CPU, 20.685 ms for the GPU kernel and 25.435 ms for the full GPU round trip. The lesson contains all measurements.
- All 12 software tests passed with exit code 0 using `.\.venv\Scripts\python.exe -B -m unittest discover -s .\00-setup-and-tooling\03-gpu-setup-and-cloud -v`. The `pip check` command also passed. We ran the [Colab notebook](00-setup-and-tooling/03-gpu-setup-and-cloud/colab_gpu.ipynb) cells locally on the CPU. We did not upload files, start a cloud session or execute the CUDA path. Local lessons can continue.

### 13 December 2026 · Language preference

Omar requested English for existing and future project materials and code, with Arabic explanations in chat. We translated the first three lesson guides, notebook Markdown, teaching guide, roadmap and progress log. The next lesson remains Phase 00, Lesson 04.
