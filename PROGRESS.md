# Lab results | AI Engineering from Scratch

[Overview](README.md) · [Roadmap](ROADMAP.md) · [Latest lab](02-ml-fundamentals/02-linear-regression/README.md)

## Current position

**Phase 02 · ML Fundamentals** has 2 of 21 labs complete. Phase 00 remains complete at 13 of 13 labs and Phase 01 at 22 of 22. Overall progress is 37 of 542 lessons. The teaching material for 2 of 20 phases is complete. Assessment is tracked separately.

- **Current** · [02 · Linear Regression from Scratch](02-ml-fundamentals/02-linear-regression/README.md). Traced full-batch updates, verified the direct solution and evaluated a duration model on unseen requests.
- **Review** · [Phase 01 concept guide](01-math-foundations/SUMMARY.md) and [24-page PDF](01-math-foundations/SUMMARY.pdf) · [Phase 00 concept guide](00-setup-and-tooling/SUMMARY.md) and [PDF](00-setup-and-tooling/SUMMARY.pdf).
- **Assessment** · [Phase 00 exam](00-setup-and-tooling/exam/README.md) · **Pending**. [Phase 01 exam](01-math-foundations/exam/README.md) · **Pending**. Each exam is graded out of 100 independently after its first attempt. Withhold each set of solutions until that attempt. Neither exam has a grade or blocks course progress.
- **Next** · [Phase 02 · ML Fundamentals](ROADMAP.md#phase-02), Lesson 03 · Logistic Regression & Classification. It has not started.
- **Verification** · 1,231 distinct automated tests have passed across 37 labs, comprising 186 in Phase 00, 967 in Phase 01 and 78 in Phase 02. Repeated runs count once. The same 15 Linux lab tests passed on Windows and in Linux. External SSH, cloud GPU, CUDA execution and live model provider calls remain untested. The API experiment uses a simulated model.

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

### [00/06 · Python Environments](00-setup-and-tooling/06-python-environments/README.md)

```powershell
$lab = '.\00-setup-and-tooling\06-python-environments'
& "$lab\setup.ps1"
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
& $python -m pip check
```

- Reviewed the course page, lesson text, phase instructions and reference shell script. The reference contains no tests or outputs for this lesson. Adapted its setup to PowerShell to keep the upstream checkout read-only. All package installations stayed inside project virtual environments.
- Installed uv 0.13.15 and scikit-learn 1.10.0 in the project environment. Verified imports of NumPy, Matplotlib, pandas, scikit-learn, Jupyter Core, PyTorch and the Anthropic SDK. A 3 × 3 identity product passed and the CPU tensor calculation returned 14. CUDA remained unavailable.
- Compiled [legacy.lock](00-setup-and-tooling/06-python-environments/legacy.lock) and [modern.lock](00-setup-and-tooling/06-python-environments/modern.lock) from [pyproject.toml](00-setup-and-tooling/06-python-environments/pyproject.toml) with `uv pip compile` and SHA-256 hashes. Both isolated environments use Python 3.14.7. The project retained NumPy 2.5.5.
- Requesting both exact pins in a single pip dry run produced the expected `ResolutionImpossible` and exit code 1. The same [probe](00-setup-and-tooling/06-python-environments/probe.py) observed `DeprecationWarning` for `np.in1d` on NumPy 2.3.5 and `AttributeError` on 2.5.5. Both versions selected T4 and T5 using `np.isin`.
- Initial and repeat setup, comparison, all 11 [tests](00-setup-and-tooling/06-python-environments/tests/test_environments.py) and dependency checks for all three environments passed with exit code 0. Both lesson environments are ignored by Git. The last step connected import paths, lockfiles and behavior checks to safe upgrades.

### [00/07 · Docker for AI](00-setup-and-tooling/07-docker-for-ai/README.md)

Run from the project root in PowerShell 7 with Docker Desktop in Linux container mode. The [lesson](00-setup-and-tooling/07-docker-for-ai/README.md) includes the CPU tensor build and Linux test commands.

```powershell
$lab = '.\00-setup-and-tooling\07-docker-for-ai'
$file = "$lab\compose.yaml"
& $python -B "$lab\main.py"
& $python -B -m unittest discover -s $lab -v
docker compose -f $file config --quiet
docker compose -f $file up -d --build --wait --wait-timeout 90
& "$lab\verify_stack.ps1"
docker compose -f $file down
```

- Reviewed the course page, phase instructions, lesson text and reference Dockerfile and Compose configuration. The reference lesson includes no separate test or output directory. The local adaptation uses a CPU service, synthetic CSV data and a separate Qdrant database.
- Compared image layers, build caching, port publication, service discovery, bind mounts and named volumes. The API ran as UID 10001. The CSV mount was read-only. Only the API port was published, on loopback.
- Docker Engine 29.7.2 and Compose 5.3.1 built the service and started Qdrant. The HTTP calls returned 4, 2 and 1 urgent IDs at 0.50, 0.70 and 0.90. Invalid thresholds returned 400 and unknown routes returned 404. The 13 [tests](00-setup-and-tooling/07-docker-for-ai/tests/test_main.py) passed on Windows with Python 3.14.7 and in Linux with Python 3.12.16.
- The first tensor build reported missing NumPy support. Adding NumPy 2.5.5 to the tensor stage removed the warning. PyTorch 2.6.0+cpu selected T4 and T5 at 0.70, matching the standard-library result. Docker listed the API image at 177 MB and the CPU tensor image at 1.37 GB.
- The [stack check](00-setup-and-tooling/07-docker-for-ai/verify_stack.ps1) confirmed a new Qdrant container ID and verified the existing empty lab collection with a read-only request. After a Docker restart, `docker compose -f $file up -d --no-build --pull never --wait` and `docker compose -f $file exec -T api python check_db.py` verified persistence again. The final shutdown left zero lab containers and retained the named volume.
- The Windows host has Intel Iris Xe graphics. The optional CUDA configuration passed `docker build --check`. No NVIDIA image build or CUDA execution was performed. The CPU lab has no open blockers. The final comparison covered storage lifetime and separation of the backend, application runtime and database.

### [00/08 · Editor Setup](00-setup-and-tooling/08-editor-setup/README.md)

Run from the repository root in PowerShell. The [launcher](00-setup-and-tooling/08-editor-setup/open-editor.ps1) gives the editor a separate data directory and extension directory under the project environment.

```powershell
$lab = '.\00-setup-and-tooling\08-editor-setup'
& $python -m pip install -r "$lab\requirements.txt"
& "$lab\open-editor.ps1" -Install -Check
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --threshold 0.71
& $python -B "$lab\main.py" --threshold 1.5
& .\00-setup-and-tooling\06-python-environments\modern\.venv\Scripts\python.exe -B "$lab\main.py"
& $python -B -m black --check --no-cache "$lab\main.py" "$lab\tests"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m pip check
```

- Reviewed the course page, phase instructions, reference text and both VS Code configuration files. The reference lesson has no tests or generated outputs. The local [settings](.vscode/settings.json) use supported Ruff options, Python-only formatting and an explicit project interpreter default. The lab leaves auto-save and Git synchronization preferences unchanged.
- VS Code 1.150.0 found all eight recommended extensions in the isolated installation. The new profile opened the real workspace in Restricted Mode. Its trust state was left unchanged. Editor integration checks ran on a separate temporary copy of the script, settings and launch configuration with its own environment. The test session alone ran with Workspace Trust disabled.
- The isolated editor resolved its project interpreter. Pylance displayed the two float parameters and a boolean result, then reported an incorrect argument type in a scratch file. Ruff reported an unused import and Black formatted a comparison on save. The [launch profile](.vscode/launch.json) stopped on the conditional breakpoint for T4, evaluated `(0.7, 0.7, True)` and exited with code 0.
- The script and [notebook](00-setup-and-tooling/08-editor-setup/kernel_check.ipynb) selected T4 and T5 at 0.70, then T5 at 0.71. An invalid threshold returned 2. The nested environment from Lesson 06 returned 1 as expected. Temporarily substituting a strict comparison in memory dropped T4 and failed the equality test. Restoring the inclusive rule passed the test.
- All 12 tests passed, including the [boundary and launcher tests](00-setup-and-tooling/08-editor-setup/tests/test_main.py) and [clean kernel replay](00-setup-and-tooling/08-editor-setup/tests/test_kernel.py). Black 26.12.0, Ruff 0.17.7 and pip dependency checks passed. Notebook execution used nbclient and a fresh local kernel. The interactive kernel picker and remote SSH session were not exercised. No host credentials or global editor settings were changed. The stopping point was the comparison of static analysis, runtime inspection and boundary tests.

### [00/09 · Data Management](00-setup-and-tooling/09-data-management/README.md)

Run from the repository root in PowerShell. The standard-library split works independently of the format and Hub examples.

```powershell
$lab = '.\00-setup-and-tooling\09-data-management'
& $python -B "$lab\main.py" --plain
& $python -B "$lab\main.py" --train 70 --validation 15
& $python -B "$lab\main.py" --verify
& $python -B "$lab\main.py" --seed 43 --verify
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\formats.py"
& $python -B "$lab\hub_cache.py"
& $python -B "$lab\hub_cache.py" --offline
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache "$lab\main.py" "$lab\formats.py" "$lab\hub_cache.py" "$lab\tests"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase instructions, lesson text, reference utility and dataset helper. The reference provides no separate tests. Its page reserves 20% for test alone, then 12.5% of the remaining rows for validation. This gives 70/10/20 on the sample. The utility aims for 80/10/10 by dividing a combined holdout. The local version uses integer sizes and an independent [selection brief](00-setup-and-tooling/09-data-management/outputs/prompt-data-helper.md).
- With seed 42, the plain split contained 8/0/1 urgent tickets. Stratification produced 7/1/1 while keeping the sizes at 16/2/2. The alternate percentages gave 14/3/3. The [saved manifest](00-setup-and-tooling/09-data-management/outputs/split-manifest.json) matched with zero ID overlap and full coverage. Seed 43 failed verification as expected with exit code 2.
- Installed datasets 5.2.0, huggingface_hub 2.7.0 and PyArrow 26.0.1 inside the project environment. The offline CSV loader reused its Arrow cache. Streaming returned the same three preview records. CSV, JSONL, Parquet and Arrow IPC preserved every value in both batches. CSV used 786 bytes against 1,685 for Parquet on the original table. Repeating summaries with unique IDs for a storage-only sample gave 81,925 and 6,919 bytes respectively.
- Downloaded a pinned public training file with 8,530 rows and a 612-byte model configuration. The offline replay read both from the lesson cache. Windows used the Hub fallback for unavailable symlinks. No system setting changed. Git ignores the generated work directory. Full model weights, remote streaming, Git LFS, DVC and cloud storage were outside the local run.
- All 19 [tests](00-setup-and-tooling/09-data-management/tests/test_main.py), formatting, lint and dependency checks passed. The stopping point was the difference between cached files, source fingerprints and reproducible assignments. No open local execution issues remain.

### [00/10 · Terminal & Shell](00-setup-and-tooling/10-terminal-and-shell/README.md)

Run from the repository root in PowerShell 7 on Windows. The Bash command uses the Git for Windows installation. The optional container requires Docker Desktop in Linux container mode.

```powershell
$lab = '.\00-setup-and-tooling\10-terminal-and-shell'
& "$lab\run_lab.ps1"
$gitRoot = Split-Path (Split-Path (Get-Command git.exe).Source)
& "$gitRoot\bin\bash.exe" --noprofile --norc ./00-setup-and-tooling/10-terminal-and-shell/run_bash.sh
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache "$lab\main.py" "$lab\tests"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
docker build --tag ai-shell-lab:local $lab
docker run --rm --network none --pids-limit 128 --memory 256m ai-shell-lab:local
```

- Reviewed the course page, phase instructions, lesson text and reference shell helpers. The reference has no separate tests or outputs for this lesson. The local helpers stay within the calling shell. The PowerShell runner monitors only the Python process it starts. Neither runner changes a startup profile.
- PowerShell 7.7.0 and Git Bash 5.3.15 generated matching 100-row logs. The first and last simulated losses were 1.0000 and 0.0100. A deliberately combined log failed validation on the first diagnostic line. Interrupting before epoch 4 produced three rows, producer status 3 and summary status 1.
- The Bash pipeline reported stage statuses 3, 0 and 0. The overall status changed from 0 to 3 with `pipefail`. The first run also revealed that alias expansion was disabled in noninteractive Bash. Enabling it inside the runner fixed the error filter. The final PowerShell and Bash scripts both passed.
- Docker Engine 29.7.2 ran the [session check](00-setup-and-tooling/10-terminal-and-shell/linux_lab.sh) with no external network, host mounts or published ports. A temporary terminal client attached twice. The three panes ran the simulator, htop and a live tail. The final row and completion marker were verified. An SSH loopback connection, scp upload and rsync download passed byte comparison. The container was removed after the run. GPU monitors, port forwarding and external SSH hosts were not exercised.
- All 14 [tests](00-setup-and-tooling/10-terminal-and-shell/tests/test_main.py), Black, Ruff and dependency checks passed. No additional host Python packages were required. The stopping point was checking both process status and log completeness before accepting a run.

### [00/11 · Linux for AI](00-setup-and-tooling/11-linux-for-ai/README.md)

Run from the repository root in PowerShell. The [launcher](00-setup-and-tooling/11-linux-for-ai/run_linux.ps1) uses Docker Desktop in Linux container mode and a second build context for the [synthetic input](00-setup-and-tooling/09-data-management/data/tickets.csv).

```powershell
$lab = '.\00-setup-and-tooling\11-linux-for-ai'
& $python -B "$lab\main.py" mode 640
& $python -B "$lab\main.py" mode 750
& $python -B "$lab\main.py" report
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache "$lab\main.py" "$lab\tests"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
& "$lab\run_linux.ps1"
```

- Reviewed the course page, phase guidance and reference lesson. The reference provides no separate implementation, tests or outputs. The local application pairs permission decoding with a real CSV report and a [Linux integration check](00-setup-and-tooling/11-linux-for-ai/check_linux.sh).
- The Debian-based image installed curl and procps through APT. The worker ran with UID and GID 10001. It read the group-readable source at mode 640 and copied it to temporary storage. Directory mode 400 allowed listing and blocked opening the known file with exit code 3. Adding owner search access changed the directory to 500 while leaving the file at 640. The wrong filename case returned 4. Mode 100 allowed the known path while denying a listing.
- Both environments counted 20 tickets, including nine urgent and eleven routine. The script used a creation mask of 027 and verified a report mode of 640. The first HTTP attempt raced server startup. Waiting for the listening message fixed it. The final run checked the process and disk usage, downloaded the report over loopback, verified byte equality and stopped the child with SIGTERM.
- All 15 [tests](00-setup-and-tooling/11-linux-for-ai/tests/test_main.py) passed in both environments, including comparison of 512 basic modes against the standard library. Black, Ruff and pip checks passed. No host packages or permission settings changed. Both temporary containers were removed. No WSL setup, systemd service or GPU host was required or tested. The stopping point was distinguishing directory listing, path traversal and file access. No open local blockers remain.

### [00/12 · Debugging & Profiling](00-setup-and-tooling/12-debugging-and-profiling/README.md)

Run from the repository root in PowerShell. Use the project interpreter defined above. The standard library path reads the ticket labels and split manifest from Lesson 09. The [optional packages](00-setup-and-tooling/12-debugging-and-profiling/requirements.txt) enable the tensor, event and line profiling experiments.

```powershell
$lab = '.\00-setup-and-tooling\12-debugging-and-profiling'
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\main.py"
@('p scores.shape', 'p labels.shape', 'p (scores - labels).shape', 'p scores.device', 'p scores.dtype', 'p torch.isfinite(scores).all().item()', 'c') | & $python -B "$lab\tensor_lab.py" --debug --record
& $python -B "$lab\profile_scores.py"
& $python -B "$lab\profile_scores.py" --lines
& $python -B "$lab\profile_scores.py" --training
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache "$lab\main.py" "$lab\profile_scores.py" "$lab\tensor_lab.py" "$lab\tests"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase guidance, reference notes, debugging script and output prompt. There were no upstream lesson tests. The local lab uses a real conditional breakpoint and a separate [Python calculation](00-setup-and-tooling/12-debugging-and-profiling/main.py) to check PyTorch results.
- In pdb, subtracting shapes `[2, 1]` and `[2]` produced `[2, 2]`. Removing the singleton output axis preserved the batch and changed four comparisons into two. Both implementations agreed on 0.04. Guards rejected wrong shapes, non-finite values, incompatible dtypes, a simulated device mismatch and repeated split IDs.
- Across 100,000 repeated pairs, eight timed runs per method yielded median times of 9.955 ms for a list and 9.883 ms for a streaming sum in one run. Both returned 0.04. Peak traced Python allocations were 3,198,640 and 464 bytes respectively, excluding prepared inputs. The timing gap varied. A warmed training profile with event writing disabled recorded 60 loss calls in 20 updates.
- Three CPU recordings agreed with the [loss chart](00-setup-and-tooling/12-debugging-and-profiling/outputs/loss-curves.svg). Validation MSE reached 2.47289e-07 at step 9 and rose to 0.0395495 by step 20 as training MSE fell to 0.071312. Two validation records are insufficient to assess generalization. The local TensorBoard server exposed both losses, gradient norms and parameter and gradient histograms. It was stopped after verification.
- All 17 software tests passed in the project environment. Black, Ruff and pip checks passed. The launch configuration was checked without running the VS Code GUI. The device guard used a metadata-only tensor. CUDA profiling remains untested. No open local blockers remain. The stopping point was interpreting the two curves and separating time from allocation measurements. Continue with Lesson 13 before the phase exam.

### [00/13 · Python for AI Engineering](00-setup-and-tooling/13-python-for-ai-engineering/README.md)

Run from the repository root in PowerShell using the project interpreter defined above. The core lab uses the standard library. The installed NumPy 2.5.5 enabled the optional comparison without additional packages.

```powershell
$lab = '.\00-setup-and-tooling\13-python-for-ai-engineering'
& $python -B "$lab\pitfalls.py"
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --seed 8
& $python -B "$lab\measure.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase guidance, local reference notes, Python implementation, tests and review prompt. The course page and remote Python source describe the same core experiment as the pinned local reference. The GitHub directory and separate remote test file were unavailable through the web reader. The local test source was readable. The course page links directly to Linear Algebra Intuition. The local sequence includes a phase assessment first.
- The local fixture has 20 synthetic service windows with stable IDs. Both CSV and JSON round trips preserved all records. A private seeded shuffle on ID-sorted rows gave a 16/4 split. Batches had sizes 6, 6 and 4. The exhausted iterator visited 16 then 0 records. Fresh iterators visited 16 twice. The separate Python examples reproduced shared rows and a shared default argument.
- For seed 7, changing latency units flipped the raw R18 prediction. The standardized squared distances stayed at 3.45 and 2.25 in both units. The scaled experiment classified three of four held-out records correctly, missing R19. Seed 8 held out a different set with four correct predictions. The comparison illustrates sensitivity to sample selection.
- NumPy and Python agreed on the transformed training and test entries and the dot product of 100,000 pairs. One seven-run measurement gave medians of 11.768 ms for the Python generator and 0.273 ms for NumPy on prepared arrays. Timing varied across runs. Traced list and generator peaks were 3,198,616 and 448 bytes, excluding inputs.
- All 26 [software tests](00-setup-and-tooling/13-python-for-ai-engineering/tests/test_pipeline.py) passed, including short batches, ID overlap, held-out isolation, unit conversion and the NumPy check. Black, Ruff and pip checks passed. No open local blockers remain.
- **Stopping point** · Phase 00 lessons complete. The [assessment](00-setup-and-tooling/exam/README.md) includes seven sections, a [response template](00-setup-and-tooling/exam/attempt.md) and a [synthetic project fixture](00-setup-and-tooling/exam/data/predictions.csv). Await the first attempt. Software verification does not contribute to the learner's score.

### [01/01 · Linear Algebra Intuition](01-math-foundations/01-linear-algebra-intuition/README.md)

Run from the learning project root in Windows PowerShell with the interpreter defined above. The reference command uses the sibling checkout in read-only mode after inspection. The application uses the standard library. Both [optional dependencies](01-math-foundations/01-linear-algebra-intuition/requirements.txt) were already installed.

```powershell
$lab = '.\01-math-foundations\01-linear-algebra-intuition'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\01-linear-algebra-intuition'
& $python -I -B -X utf8 "$ref\code\vectors.py"
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --archive-retries 2
& $python -B "$lab\main.py" --archive-retries 0
& $python -B "$lab\compare.py"
& $python -B "$lab\compare.py" --torch
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- The course page and the local lesson agree on the sequence from Python for AI Engineering through Linear Algebra Intuition to Vectors, Matrices & Operations. The pinned reference directories matched all 542 roadmap paths in order. Reviewed the phase instructions, English lesson, Python and Julia files and tutor prompt. The reference lesson has no separate software tests. The page shows selected snippets. The full Python file adds methods for angles, projection and rank. The Julia file covers a smaller set of operations and was reviewed only.
- The isolated reference run exited with code 0. It normalized (1, 2, 3) to approximately (0.267261, 0.534522, 0.801784), projected (3, 4) onto the horizontal axis and reported a residual of (0, 4) with dot product 0.
- The local application scored A and B at 25 and 30 by dot product and 1 and 0.6 by cosine. Reducing B from (10, 0) to (2, 0) changed its dot product to 6 as predicted. Both runs returned unit query (0.6, 0.8), angle 53.13 degrees, projection (3, 0), residual (0, 4) and exit code 0. The zero direction triggered the expected CLI error with exit code 2.
- Row elimination found rank 2 in the three-column feature matrix. Modified Gram–Schmidt retained two perpendicular unit vectors. A matrix-vector product computes the weighted sum for each output of a bias-free linear layer. The two-stage and composed transformations both returned (7, -1). Reversing the field order flipped the second output to +1.
- NumPy 2.5.5 agreed on vector calculations, projection, matrix products, rank and the plane from reduced QR. PyTorch 2.15.0+cpu reproduced the layer output and the dot-product gradient (10, 0). Both comparison runs, all 29 [geometry](01-math-foundations/01-linear-algebra-intuition/tests/test_geometry.py) and [application](01-math-foundations/01-linear-algebra-intuition/tests/test_lab.py) tests, Black, Ruff and pip checks passed with exit code 0. No GPU execution or live incident service was used. No open local execution issues remain.
- **Stopping point** · Completed the geometric interpretation of the search result, projection, independent directions and linear layer. Continue with [Phase 01 · Lesson 02](ROADMAP.md#phase-01), Vectors, Matrices & Operations. The Phase 00 exam remains pending independently.

### [01/02 · Vectors, Matrices & Operations](01-math-foundations/02-vectors-matrices-operations/README.md)

Run from the learning project root in Windows PowerShell using the interpreter defined above. The core run disables site packages. The [optional comparisons](01-math-foundations/02-vectors-matrices-operations/compare.py) used the existing project environment.

```powershell
$lab = '.\01-math-foundations\02-vectors-matrices-operations'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\02-vectors-matrices-operations'
& $python -I -B -X utf8 "$ref\code\matrices.py"
& $python -B -S "$lab\main.py"
& $python -B "$lab\main.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\compare.py" --torch
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase instructions, English notes, Python and Julia implementations and matrix prompt. There are no separate upstream lesson tests. The page builds one layer. The full Python file adds broadcast checks and a seeded two-layer run. The Julia file also previews later topics and was reviewed only. The website shortens the next title to Matrix Transformations. The roadmap retains the original folder and full title.
- The isolated read-only reference run returned determinant 10 for its example and final values (-0.1037, 0.0308) for its seeded network. It exited with code 0.
- The local [classes](01-math-foundations/02-vectors-matrices-operations/algebra.py) cover vector arithmetic, element-wise multiplication, matrix products, transpose, broadcasting, ReLU, identity, recursive determinants and adjugate inverses. The [area diagram](01-math-foundations/02-vectors-matrices-operations/outputs/area.svg) shows orientation reversal and loss of a dimension.
- The two raw rows (7, 2) and (7, 11) became (2, 0) and (2, 8) with one bias per output. A deliberate column bias gave B (4, 8). Reversing the inputs gave B (2, 6) with that same error. The guarded computation matched individual results and preserved ordering. The weight determinant was -3. Undoing the offsets and weights recovered both original inputs before ReLU.
- The untrained 3 to 4 to 2 example had four zero hidden outputs at seed 7. Seed 42 left one active value and produced (-1.62918, 0.482896). NumPy 2.5.5 agreed on both runs, the products, the correct and wrong broadcasts, the 2 × 2 and 3 × 3 inverses and a direct solve. PyTorch 2.15.0+cpu agreed before and after ReLU.
- Both application runs, both comparison modes, all 30 [algebra](01-math-foundations/02-vectors-matrices-operations/tests/test_algebra.py) and [layer](01-math-foundations/02-vectors-matrices-operations/tests/test_layer.py) tests, Black, Ruff and dependency checks passed with exit code 0. No packages were added. The demonstration used synthetic inputs on CPU. Training, GPU execution and a live Java endpoint were outside this lab. No open local blockers remain.
- **Stopping point** · Completed the forward calculation, the batch-order check and the limits of reversing a layer. Continue with [Phase 01 · Lesson 03](ROADMAP.md#phase-01), Matrix Transformations & Eigenvalues. The Phase 00 assessment remains pending.

### [01/03 · Matrix Transformations & Eigenvalues](01-math-foundations/03-matrix-transformations/README.md)

Run from the learning project root in Windows PowerShell.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\03-matrix-transformations'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\03-matrix-transformations'
& $python -I -B -X utf8 "$ref\code\transformations.py"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --geometry
& $python -B "$lab\compare.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase instructions, English notes, Python and Julia implementations and visualization prompt. The reference lesson has no separate tests. The isolated reference Python run exited with code 0. The two operation orders sent (1, 0) to (0, 0.5) and (0, 2). The symmetric example had eigenvalues 3 and 1. Julia was reviewed only. The page points ahead to PCA in Phase 02. The verified roadmap introduces dimensionality reduction in Phase 01, Lesson 10. The order is unchanged.
- The [geometry implementation](01-math-foundations/03-matrix-transformations/transforms.py) covers 2D and 3D rotation, scaling, shear, reflection and composition. The [corner diagram](01-math-foundations/03-matrix-transformations/outputs/order.svg) shows (2, 1) moving to (-2, 1) or (-0.5, 4) with determinant 1 in both cases. The extended run without site packages traced four square corners, three rotation axes and eight circle points. The combined determinant matched the product 1.2.
- The [2D solver](01-math-foundations/03-matrix-transformations/spectrum.py) found the two diagonal eigenlines of the symmetric example. Both residuals printed as 0.00e+00. Reconstructing the matrix recovered rows (2, 1) and (1, 2). Three passes sent (2, 1) to (41, 40). The previous weights sent (3, 4) through (7, 2) to (9, 12) without bias or ReLU. A quarter turn produced the complex roots i and -i. The solver returns vectors only for real roots.
- [NumPy 2.5.5](01-math-foundations/03-matrix-transformations/compare.py) agreed on the geometry and all ten spectra. Interpreting the symmetric example as covariance gave a 75% share of variance along the first principal direction. Both local runs, the comparison, all 29 [geometry](01-math-foundations/03-matrix-transformations/tests/test_transforms.py) and [spectrum](01-math-foundations/03-matrix-transformations/tests/test_spectrum.py) tests, Black, Ruff and dependency checks passed with exit code 0. No packages were added. Only synthetic coordinates were used on CPU. Pixel resampling and model training were outside this lab. No local blockers remain.
- **Stopping point** · Completed the keypoint check, eigenvalue derivation, real diagonalization, repeated updates and failure cases. Continue with [Phase 01 · Lesson 04](ROADMAP.md#phase-01), Calculus for ML: Derivatives & Gradients. The Phase 00 assessment remains pending.

### [01/04 · Calculus for ML — Derivatives & Gradients](01-math-foundations/04-calculus-for-ml/README.md)

Run from the learning project root in Windows PowerShell.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\04-calculus-for-ml'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\04-calculus-for-ml'
& $python -I -B -X utf8 "$ref\code\derivatives.py"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B "$lab\compare.py"
& $python -B "$lab\compare.py" --torch
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase instructions, English notes, Python and Julia code and gradient guide. No upstream lesson tests were present. Julia was reviewed only. The page mentions automatic differentiation in Phase 03, while the next lesson and the verified roadmap introduce it in Phase 01, Lesson 05. All 542 roadmap rows match the local reference directories in order.
- The isolated reference Python run exited with code 0. It found the gradient (8, 7), reached x = 0.057646 after 20 updates on the square and fitted approximately 2.08x + 0.73 after 200 updates on its five samples. Its regression log pairs pre-update loss with updated parameters. The local [driver](01-math-foundations/04-calculus-for-ml/main.py) evaluates each logged loss at the displayed parameters.
- The [single-weight and line examples](01-math-foundations/04-calculus-for-ml/model.py) show the effect of step size and averaging. With slope -18, increasing the rate from 0.05 to 0.15 changed the next loss from 0.09 to 26.01. The two-row MSE gradient was (-10, -4). A mean update produced MSE 0.89 before and after duplicating the rows. Summed gradients at the same rate produced 0.16 and 8.84 respectively.
- The [training path](01-math-foundations/04-calculus-for-ml/outputs/descent.svg) reached w = 1.999995, b = 4.000011 and MSE 2.404109e-11 after 600 updates. At the unused input 2, the prediction was 8.000002 for target 8. The [numerical checks](01-math-foundations/04-calculus-for-ml/calculus.py) covered partial derivatives, a corner, the previous Jacobian, second derivatives, Hessian eigenvalues, Taylor approximations and a midpoint integral. The extended run included one- and two-dimensional descent and a quartic comparison that took 65 plain steps and 42 with momentum 0.5.
- [NumPy 2.5.5](01-math-foundations/04-calculus-for-ml/compare.py) matched all 601 states, least squares, Jacobian and Hessian checks. PyTorch 2.15.0+cpu verified the MSE, gradients, Hessian, gradcheck and ten binary loss and derivative pairs. Both program modes, both comparisons, all 34 [calculus](01-math-foundations/04-calculus-for-ml/tests/test_calculus.py) and [model](01-math-foundations/04-calculus-for-ml/tests/test_model.py) tests with and without site packages, Black, Ruff and dependency checks passed with exit code 0. No packages were added. The experiment used synthetic data on CPU. GPU training, live traffic and Java deployment were outside the lab. No local blockers remain.
- **Stopping point** · Completed the derivations, manual line fit, gradient checks and curvature diagnostics. Continue with [Phase 01 · Lesson 05](ROADMAP.md#phase-01), Chain Rule & Automatic Differentiation. The Phase 00 assessment remains pending.

### [01/05 · Chain Rule & Automatic Differentiation](01-math-foundations/05-chain-rule-and-autodiff/README.md)

Run from the learning project root in Windows PowerShell.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\05-chain-rule-and-autodiff'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\05-chain-rule-and-autodiff'
& $python -I -B -X utf8 "$ref\code\autodiff.py"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B "$lab\compare.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the course page, phase instructions, English notes, Python and Julia implementations and autodiff guide. The raw web endpoint was unavailable. The GitHub file view and local reference were accessible. The reference Python file includes demo assertions and five gradient checks, with no separate test suite. The site introduces dual numbers as an exercise. The local lab implements both modes. Julia was reviewed only. The 542 roadmap rows still match the local reference directories in order.
- The isolated Python reference exited with code 0. The first ReLU output was 7 with gradients (3, 2). All five numerical checks passed. After 100 updates its XOR scores rounded to (-0.853, 0.771, 0.801, -0.753). It uses the sum of four squared errors with learning rate 0.05. The local [network](01-math-foundations/05-chain-rule-and-autodiff/network.py) uses the mean with rate 0.20 to preserve the update.
- The [engine](01-math-foundations/05-chain-rule-and-autodiff/autodiff.py) implements local slopes, iterative topological ordering, reverse accumulation, scalar seeds and forward-mode dual numbers. Both modes and central differences gave (-10, -4) for the previous mean loss of 5. One step gave (1.5, 4.2) and loss 0.89. A disconnected copy of the weight preserved loss 5 and removed the original gradient. Repeated operands in x times x plus x gave slope 7 at 3.
- At seed 42 the maximum absolute discrepancy across 17 initial gradients was 4.70e-11. The [XOR run](01-math-foundations/05-chain-rule-and-autodiff/outputs/xor.svg) reduced MSE from 1.037266 to 0.043593 over 100 updates and classified all four training rows correctly. The [PyTorch comparison](01-math-foundations/05-chain-rule-and-autodiff/compare.py) matched scores, losses, parameters and gradients in 101 states on CPU float64. It also passed gradcheck, matched five ReLU derivatives in three regimes and demonstrated gradient accumulation across separate calls.
- Both local program modes, the comparison, all 37 [engine](01-math-foundations/05-chain-rule-and-autodiff/tests/test_autodiff.py) and [network](01-math-foundations/05-chain-rule-and-autodiff/tests/test_network.py) tests with and without site packages, Black, Ruff and pip check exited with code 0. No packages were added. The engine supports first-order scalar derivatives and resets reachable gradients per call. All XOR rows were training data. GPU training and live deployment were outside the lab. No local blockers remain.
- **Stopping point** · Completed the chain rule, the two differentiation modes, shared paths, numerical checks and XOR training. Continue with [Phase 01 · Lesson 06](ROADMAP.md#phase-01), Probability & Distributions. The Phase 00 assessment remains pending.

### [01/06 · Probability & Distributions](01-math-foundations/06-probability-and-distributions/README.md)

Run from the learning project root in Windows PowerShell. The reference script has an optional plot writer. Isolated mode with site packages disabled skipped that branch.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\06-probability-and-distributions'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\06-probability-and-distributions'
& $python -I -B -S -X utf8 "$ref\code\probability.py"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S "$lab\figure.py"
& $python -B "$lab\compare.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [course page](https://aiengineeringfromscratch.com/learn/math-foundations/probability-and-distributions), phase notes, reference English lesson, Python and Julia sources, and distribution selection guide. The lesson includes demonstrations and no separate software test suite. GitHub's Python file view and the local reference were accessible. The 542 roadmap rows match the reference lesson directories in order.
- The isolated reference Python demonstration exited with code 0. It reported a three-class loss of 0.4170, log probability −230.2585 for 50 tokens and SD 0.0524 for means of 30 draws. The reference plot and Julia program were not run. The course overflow illustration depends on the numeric format. Local Python evaluated exp(102) as 1.9863e+44 and raised OverflowError for exp(1002). The local sampler uses log1p to handle a zero uniform draw and rejects invalid conditioning probabilities.
- The [request log](01-math-foundations/06-probability-and-distributions/main.py) produced a 14% slow rate across 100 synthetic records, 5% among hits and 50% among misses. The two-point penalty model gave mean 14 ms, variance 1204 ms² and SD 34.70 ms. A separate 6 × 6 queue and shard model factored into its marginals. Covered probability mass, density, intervals, Bernoulli, categorical, Poisson, uniform, normal and exponential models.
- With 10,000 draws the sampled exponential mean was 0.4960 s against 0.5 s. The first histogram bin held 0.3929 against 0.3935 expected. [Uniform batch means](01-math-foundations/06-probability-and-distributions/outputs/means.svg) gave observed SDs 0.2877, 0.2023, 0.1286 and 0.0524 at sizes 1, 2, 5 and 30. The seeded [generator](01-math-foundations/06-probability-and-distributions/figure.py) uses identical density axes.
- The [classifier](01-math-foundations/06-probability-and-distributions/scoring.py) gave probabilities (0.665241, 0.244728, 0.090031). The second class had loss 1.407606. A gap of 1000 gave a rounded probability of zero and finite loss 1000. A 200-token product rounded to zero while the best log score remained −921.0340. [NumPy and PyTorch](01-math-foundations/06-probability-and-distributions/compare.py) matched the marginals, moments, 40,000 means, twelve Poisson masses, three normal areas and four classifier cases including gradients on CPU float64. The five-class loss matched at 0.420881200.
- Both local program modes, SVG generation, the comparison, all 41 [distribution](01-math-foundations/06-probability-and-distributions/tests/test_probability.py), [sampling](01-math-foundations/06-probability-and-distributions/tests/test_sampling.py) and [scoring](01-math-foundations/06-probability-and-distributions/tests/test_scoring.py) tests with and without site packages, Black, Ruff and pip check exited with code 0. No new packages were needed. The log is synthetic. No production calibration, live traffic, Java integration or GPU run was attempted. No local blockers remain.
- **Stopping point** · Completed probability models, conditional rates, simulation, the central limit theorem, log scores and cross-entropy. Continue with [Phase 01 · Lesson 07](ROADMAP.md#phase-01), Bayes' Theorem & Statistical Thinking. The Phase 00 assessment remains pending.

### [01/07 · Bayes' Theorem & Statistical Thinking](01-math-foundations/07-bayes-theorem/README.md)

Run from the learning project root in Windows PowerShell. The TypeScript reference ran directly with Node 24.19.0. Both reference programs were reviewed for side effects before execution.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\07-bayes-theorem'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\07-bayes-theorem'
& $python -I -B -S -X utf8 "$ref\code\bayes.py"
node --no-warnings --disable-warning=ExperimentalWarning "$ref\code\bayes.ts"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -X utf8 "$lab\figure.py"
& $python -B "$lab\compare.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/bayes-theorem), phase notes, English reference, Python and TypeScript programs and Bayesian reasoning prompt. The reference lesson has demonstrations and no standalone software tests. All 542 roadmap rows match the local reference order. Both reference runs exited with code 0. Their 100,000-pair A/B simulations gave 0.9227 and 0.9239 using different random generators. Both agreed on the sequential updates and rate estimates.
- Reused the previous lab's synthetic request table. Among slow requests the cache miss probability was 10/14 or 71.43%. A 1% prior with the same likelihoods gave 9.17%. A rare fault example gave 0.980392% after one alarm and 49.5% after two conditionally independent alarms. A duplicate added no information.
- Implemented a [multinomial classifier](01-math-foundations/07-bayes-theorem/classifier.py) for six synthetic support tickets. Token frequencies and document frequencies have separate denominators. The two-word ticket scored 75% for cache using add-one smoothing and 81.82% with the optional length feature. Tested unknown words, impossible messages, long texts, class ties and five smoothing settings including zero.
- The [rate model](01-math-foundations/07-bayes-theorem/inference.py) estimated 7 successes in 10 trials at 0.700000 by MLE. With a Beta(2, 2) prior, the [posterior](01-math-foundations/07-bayes-theorem/outputs/rate-update.svg) had MAP 0.666667 and mean 0.642857. A separate uniform prior gave Beta(22, 20) for four batches, identical to pooled counts. Covered conditional independence, regularization, credible and confidence intervals.
- [Library checks](01-math-foundations/07-bayes-theorem/compare.py) matched scikit-learn for 10 messages at four positive smoothing levels and SciPy for four posterior means and deviations. A seeded simulation of 100,000 rate pairs gave 92.541% for B exceeding A. Integration gave 92.448038%, a difference of 1.12 simulation standard errors. Relative lift had median 29.59% and a central 90% credible interval from −3.63% to 75.19%. Numerical integration also verified all three lift quantiles.
- Both application modes, figure generation, comparison, 37 [inference](01-math-foundations/07-bayes-theorem/tests/test_inference.py) and [classifier](01-math-foundations/07-bayes-theorem/tests/test_classifier.py) tests with and without site packages, Black, Ruff and pip check exited with code 0. No packages were added. Experiments used synthetic inputs. No live deployment, generalization study or real traffic experiment was performed. No local blockers remain.
- **Stopping point** · Completed Bayes' theorem, Naive Bayes, parameter estimation, conjugate updating and Bayesian A/B comparison. Continue with [Phase 01 · Lesson 08](ROADMAP.md#phase-01), Optimization — Gradient Descent Family. The Phase 00 assessment remains pending.

### [01/08 · Optimization — Gradient Descent Family](01-math-foundations/08-optimization/README.md)

Run from the learning project root in Windows PowerShell. The Python reference uses only math and prints its results.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\08-optimization'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\08-optimization'
& $python -I -B -S -X utf8 "$ref\code\optimizers.py"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -X utf8 "$lab\figure.py"
& $python -B "$lab\compare.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Read the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/optimization), phase instructions, local English notes, Python and Julia implementations and optimizer guide. The GitHub file views and raw endpoint were inaccessible via the web tool. The local reference had demonstrations and no separate test suite. Julia was unavailable on PATH. The 542 reference lesson directories match the roadmap in order.
- Reference Python exited with code 0. The deterministic Rosenbrock example uses a strict 1e-4 threshold for the trajectory and 0.01 for the rate sweep. The local [experiments](01-math-foundations/08-optimization/experiments.py) track both, plus the first step that stays under 1e-4 through the end. GD at 0.0005 and momentum at 0.0001 with coefficient 0.9 ended at 0.04083385 and 0.00355685. The added RMSprop run at 0.001 ended at 0.00024709.
- [Adam](01-math-foundations/08-optimization/optimizers.py) at 0.01 first crossed 1e-4 on step 767 in both Python implementations. The local final loss was 2.0370e-10 versus 8.1786e-10 with the reference arithmetic order. A controlled reordering reproduced the latter. The local fixed-rate run stayed below 1e-4 from 4,850. The [step decay run](01-math-foundations/08-optimization/outputs/adam-loss.svg) stayed below it from 767. Momentum 0.99 first crossed on 278 and stayed below from 1,103. GD rates 0.005 and 0.01 triggered the divergence guard on attempts 7 and 5.
- Compared constant, staircase, exponential, cosine and warmup plus cosine schedules. Covered convexity, curved valleys, stationary saddle points and the exact quadratic stability range. All four methods stayed at the exact saddle from a cold start. Over 80 passes through the previous 7/10 example, batch sizes 10, 2 and 1 produced estimates 0.699979, 0.702297 and 0.719322 from 80, 400 and 800 updates.
- [PyTorch CPU float64](01-math-foundations/08-optimization/compare.py) matched the first 100 independent updates of each method with maximum absolute weight gap 1.11e-16. It also matched binary losses and gradients at six logits and three schedules across 5,000 rates each. Warmup was tested locally. Framework trajectories beyond 100 updates, GPU training, validation performance and deployment were outside the experiment.
- Both application modes, SVG generation, library comparison, all 38 [optimizer](01-math-foundations/08-optimization/tests/test_optimizers.py) and [experiment](01-math-foundations/08-optimization/tests/test_experiments.py) tests with and without site packages, Black, Ruff and pip check exited with code 0. No dependencies were installed. No local blockers remain.
- **Stopping point** · Completed the gradient descent family, optimizer memory, batch effects, schedules and loss geometry. Continue with [Phase 01 · Lesson 09](ROADMAP.md#phase-01), Information Theory — Entropy, KL Divergence. The Phase 00 assessment remains pending.

### [01/09 · Information Theory — Entropy and KL Divergence](01-math-foundations/09-information-theory/README.md)

Run from the learning project root in Windows PowerShell. Both reference programs compute examples in memory and print their results. The Node runtime can run the TypeScript reference directly.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\09-information-theory'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\09-information-theory'
& $python -I -B -S -X utf8 "$ref\code\information_theory.py"
node --no-warnings "$ref\code\information_theory.ts"
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -S -X utf8 "$lab\figure.py"
& $python -B "$lab\compare.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Read the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/information-theory), phase overview, English lesson notes, [reference Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/09-information-theory/code/information_theory.py), TypeScript and metric guide. No separate automated tests were present in the reference lesson. Both reference programs exited with code 0. Both gave 1.1568 bits for the fixed three-class source. Their random generators produced different samples, with sequence perplexities 81.23 and 72.72 respectively. The Python reference logs a softmax probability while the TypeScript version uses log-sum-exp.
- Rechecked the [previous fit](01-math-foundations/08-optimization/experiments.py) at batch size 10. Its probability 0.699979 gave mean loss 0.610864 nats. The [new calculation](01-math-foundations/09-information-theory/information.py) gives the same rounded entropy for seven successes in ten observations. The [curve](01-math-foundations/09-information-theory/outputs/loss-curve.svg) shows additional costs of 0.082283 and 0.153664 nats at constant forecasts of 50% and 90%. Reversing the comparison of a 90% forecast and a 50% forecast changed KL from 0.531004 to 0.736966 bits.
- Covered surprise, coding units, likelihood, joint and conditional entropy, mutual information, feature ranking and interactions. A synthetic size split with rows (5, 1) and (2, 2) gave conditional entropy 0.547596 nats and MI 0.063269 nats. The [221-letter sample](01-math-foundations/09-information-theory/examples/service.txt) gave 3.918497 bits per letter against a uniform 4.700440.
- [Classification](01-math-foundations/09-information-theory/classification.py) at index 1 with logits (5, 2, 0.5) cost 3.059114 nats. The extreme case (1000, −1000) retained a finite loss of 2000. Compared four smoothing levels, checked the score gradient by finite differences and obtained perplexity 1.632993 for two tokens and 50 for the uniform baseline. The [guide](01-math-foundations/09-information-theory/outputs/skill-information-theory.md) summarizes scoring choices.
- [SciPy and PyTorch CPU checks](01-math-foundations/09-information-theory/compare.py) matched five distribution pairs, the grouped loss and token perplexity. The largest absolute difference across seven losses and their gradients was 1.11e-16. Both application modes, figure generation, comparison, all 39 [information](01-math-foundations/09-information-theory/tests/test_information.py) and [classification](01-math-foundations/09-information-theory/tests/test_classification.py) tests with and without site packages, Black, Ruff and pip check exited with code 0. No packages were installed. No real traffic, held-out evaluation, language model training, GPU run or deployment was attempted. No local blockers remain.
- **Stopping point** · Completed Information Theory. Continue with [Phase 01 · Lesson 10](ROADMAP.md#phase-01), Dimensionality Reduction — PCA, t-SNE, UMAP. The Phase 00 assessment remains pending.

### [01/10 · Dimensionality Reduction — PCA, t-SNE, UMAP](01-math-foundations/10-dimensionality-reduction/README.md)

Run from the learning project root in Windows PowerShell. The reference checks below run the in-memory examples only. The optional experiments use the [lesson dependencies](01-math-foundations/10-dimensionality-reduction/requirements.txt) and a local ignored cache.

```powershell
$python = '.\.venv\Scripts\python.exe'
$lab = '.\01-math-foundations\10-dimensionality-reduction'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\10-dimensionality-reduction'
& $python -I -B -c "import runpy,sys; lab=runpy.run_path(sys.argv[1]); lab['demo_synthetic'](); lab['demo_reconstruction_error'](); lab['demo_kernel_pca']()" "$ref\code\dim_reduction.py"
node --no-warnings "$ref\code\dim_reduction.ts"
& $python -B -m pip --disable-pip-version-check install --no-cache-dir --only-binary=:all: umap-learn "numpy==2.5.5" "scipy==1.18.1" "scikit-learn==1.10.0"
& $python -B -S "$lab\dataset.py"
& $python -B -S "$lab\main.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\maps.py"
& $python -B "$lab\figures.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [phase index](https://aiengineeringfromscratch.com/phase/math-foundations), indexed [lesson text](https://aiengineeringfromscratch.com/learn/math-foundations/dimensionality-reduction), local English notes, phase overview, [Python example](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/10-dimensionality-reduction/code/dim_reduction.py), TypeScript, Julia and decision guide. The direct lesson URL was unavailable to the web reader. No separate automated tests were present in the reference lesson. The Python synthetic, reconstruction and ring demos and the TypeScript program exited with code 0. The Python 3D fit retained 99.93%. Julia was unavailable on PATH. The reference OpenML path was left unexecuted.
- Installed umap-learn 0.6.1, numba 0.68.1, llvmlite 0.50.0 and pynndescent 0.8.2 in the project environment. The [data loader](01-math-foundations/10-dimensionality-reduction/dataset.py) verified the public Keras MNIST archive. The local study used the first 5,000 training images scaled by 255. No system changes were needed.
- Built [PCA and RBF kernel PCA](01-math-foundations/10-dimensionality-reduction/pca.py) and [neighborhood calculations](01-math-foundations/10-dimensionality-reduction/neighborhoods.py) with the standard library. The first latency component explained 90% of variance, lost the slower-server distinction and produced MSE 1. The 24-point [rings](01-math-foundations/10-dimensionality-reduction/outputs/rings.png) separated on the first RBF axis at gamma 0.5. Independent small PCA reconstructions agreed within 6.77e-15. The five informative columns with 45 redundant or 45 noise features needed 5 or 46 components respectively for 95% [variance](01-math-foundations/10-dimensionality-reduction/outputs/variance.png).
- The [MNIST experiment](01-math-foundations/10-dimensionality-reduction/compare.py) needed 148 components for 95% variance. At 10, 50 and 200 components, per-pixel [reconstruction MSE](01-math-foundations/10-dimensionality-reduction/outputs/reconstruction.png) was 0.03401010, 0.01147254 and 0.00210954. Training-only PCA and logistic regression gave a validation tie at 90.25% for 50 and 200. Selecting 50, refitting on 4,000 development rows and evaluating on 1,000 held-out rows gave 92.1%.
- Compared [maps](01-math-foundations/10-dimensionality-reduction/outputs/methods.png) with identical inputs to the two nonlinear methods. The running reference uses PCA to 50 dimensions first, whereas the page illustrates direct mapping. Recall of original ten-neighbor sets was 4.40% for PCA in 2D, 45.46% for [t-SNE](01-math-foundations/10-dimensionality-reduction/outputs/perplexity.png) at perplexity 30 and 32.61% for [UMAP](01-math-foundations/10-dimensionality-reduction/outputs/umap.png) at 15 neighbors and minimum distance 0.1. Repeated all three UMAP fits with the initial compatibility setting explicit and matched their coordinates exactly. Verified all eight recall values by direct set intersection.
- All 46 [PCA](01-math-foundations/10-dimensionality-reduction/tests/test_pca.py) and [neighborhood](01-math-foundations/10-dimensionality-reduction/tests/test_neighborhoods.py) tests passed with and without site packages. Data verification, application, comparison, mapping, six figures, Black, Ruff and pip check succeeded. See the [selection guide](01-math-foundations/10-dimensionality-reduction/outputs/skill-dimensionality-reduction.md). The study used one layout seed and CPU execution. The official MNIST test split, deployment, production traffic and GPU execution were outside the study. No local blockers remain.
- **Stopping point** · Completed dimensionality reduction. Continue with [Phase 01 · Lesson 11](ROADMAP.md#phase-01), Singular Value Decomposition. The Phase 00 assessment remains pending.

### [01/11 · Singular Value Decomposition](01-math-foundations/11-singular-value-decomposition/README.md)

Run from the learning project root in Windows PowerShell. The reference example runs in memory. The [experiment dependencies](01-math-foundations/11-singular-value-decomposition/requirements.txt) were already available. The previous [data loader](01-math-foundations/10-dimensionality-reduction/dataset.py) verified the cached MNIST archive.

```powershell
$lab = '.\01-math-foundations\11-singular-value-decomposition'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\11-singular-value-decomposition'
$prev = '.\01-math-foundations\10-dimensionality-reduction'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\svd.py"
& $python -B -S "$prev\dataset.py"
& $python -B -S "$lab\main.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\experiments.py"
& $python -B "$lab\figures.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -S -m unittest discover -s $lab
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Checked the [phase order](https://aiengineeringfromscratch.com/phase/math-foundations), indexed [lesson text](https://aiengineeringfromscratch.com/learn/math-foundations/singular-value-decomposition), pinned phase overview, English notes, [Python implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/11-singular-value-decomposition/code/svd.py), Julia implementation and decision guide. Direct retrieval of the lesson page and live repository files was unavailable. The local reference had no separate automated tests. The Python example ran successfully and matched PCA. Its scratch function returns V, whereas NumPy returns its transpose for real arrays. Julia was unavailable on PATH.
- Built [power iteration with deflation](01-math-foundations/11-singular-value-decomposition/svd.py) and an independent [Gram matrix solver](01-math-foundations/11-singular-value-decomposition/gram.py) with the standard library. The [latency experiment](01-math-foundations/11-singular-value-decomposition/main.py) gave singular values 8.485281 and 2.828427. One layer retained 90% of centered energy with MSE 1 and erased the difference between the servers. The least-squares fit gave slope 1.5, intercept 5/3 and squared error 1/6. The shortest solution to x + y = 6 was (3, 3).
- The [comparison](01-math-foundations/11-singular-value-decomposition/compare.py) matched NumPy singular values within 8.89e-16 on both orientations of the reference matrix. Three systems and centered PCA agreed. A small singular value of 5e-9 survived direct SVD while the smallest explicit Gram eigenvalue rounded to zero. See the [geometry](01-math-foundations/11-singular-value-decomposition/outputs/geometry.png) and [selection guide](01-math-foundations/11-singular-value-decomposition/outputs/skill-svd.md).
- The [experiments](01-math-foundations/11-singular-value-decomposition/experiments.py) used one [grayscale sheet](01-math-foundations/11-singular-value-decomposition/outputs/compression.png) of 48 digits. Rank 25 retained 91.21% of energy with 9,825 scalars, yet the float32 arrays used 39,300 bytes against 37,632 raw uint8 bytes. The largest byte-saving rank was 23. The [noise study](01-math-foundations/11-singular-value-decomposition/outputs/denoising.png) minimized error against the clean signal at ranks 3, 3, 2 and 1 as noise increased.
- On 20 hidden [ratings](01-math-foundations/11-singular-value-decomposition/outputs/ratings.png), row-mean MAE was 0.5733 and rank-three MAE was 0.4442. The closest other document shared the planted [topic](01-math-foundations/11-singular-value-decomposition/outputs/topics.png) in 100 of 100 synthetic cases. The ratings, text and noise studies use controlled examples. No production data, deployment or GPU execution was involved.
- All 42 [factor](01-math-foundations/11-singular-value-decomposition/tests/test_svd.py) and [solver](01-math-foundations/11-singular-value-decomposition/tests/test_solve.py) tests passed with and without site packages. Application, comparison, experiments, five figures, Black, Ruff and pip check succeeded. No new packages were installed. No local blockers remain.
- **Stopping point** · Completed Singular Value Decomposition. Continue with [Phase 01 · Lesson 12](ROADMAP.md#phase-01), Tensor Operations. The Phase 00 assessment remains pending.

### [01/12 · Tensor Operations](01-math-foundations/12-tensor-operations/README.md)

Run from the learning project root in Windows PowerShell. Both reference checks compute in memory. The [optional packages](01-math-foundations/12-tensor-operations/requirements.txt) and verified digit archive were already available.

```powershell
$lab = '.\01-math-foundations\12-tensor-operations'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\12-tensor-operations'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\tensors.py"
node --no-warnings "$ref\code\tensors.ts"
& $python -B -S "$lab\main.py"
& $python -B -S ".\01-math-foundations\10-dimensionality-reduction\dataset.py"
& $python -B "$lab\images.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [lesson page](https://aiengineeringfromscratch.com/learn/math-foundations/tensor-operations), [phase index](https://aiengineeringfromscratch.com/phase/math-foundations), [repository directory](https://github.com/rohitg00/ai-engineering-from-scratch/tree/main/phases/01-math-foundations/12-tensor-operations), local phase overview, English notes, Python and TypeScript sources and both debugging prompts. Pinned GitHub file URLs were unavailable through the web reader. The local reference contained no separate automated tests. Both reference programs completed and their printed output matched after normalizing line endings.
- Implemented a read-only [tensor](01-math-foundations/12-tensor-operations/tensor.py) with shared storage, shape inference, strides, permutations, singleton axes, broadcasting and reductions. The reference Python class copies permutations. Our [application](01-math-foundations/12-tensor-operations/main.py) reproduced the ticket MSE of 0.34 across all pairs and 0.04 after alignment. At the same [image position](01-math-foundations/12-tensor-operations/outputs/channels.png), width scaling gave 900 and channel scaling gave 90.
- Built [einsum and pooling](01-math-foundations/12-tensor-operations/operations.py) with the standard library. The [library comparison](01-math-foundations/12-tensor-operations/compare.py) verified 94 valid broadcast pairs and 50 incompatible pairs. Eighteen contraction patterns agreed with NumPy and PyTorch. The maximum NumPy difference was 8.88e-16. A non-contiguous slice with strides (6, 2) allowed a flat view, while a transposed matrix with strides (1, 3) required a copy for flattening.
- Traced all ten stages of the course shape example on CPU. At (2, 8, 64) with four heads, the scores had shape (2, 4, 8, 8). All 64 weight rows summed to one within tolerance. The final (2, 8, 64) output differed from independent NumPy matrix products by at most 1.56e-17 in the printed comparison.
- Rebuilt the [digit grid](01-math-foundations/12-tensor-operations/outputs/digits.png) from 48 MNIST scans. Direct reshape changed intensities at 11,088 of 37,632 positions despite an identical histogram. Swapping axes 1 and 2 before the final reshape matched the independently stacked grid and recovered all 48 inputs. Added an [axis guide](01-math-foundations/12-tensor-operations/outputs/prompt-tensor-shapes.md) and a [debugging prompt](01-math-foundations/12-tensor-operations/outputs/prompt-tensor-debugger.md).
- All 48 [storage](01-math-foundations/12-tensor-operations/tests/test_tensor.py) and [operation](01-math-foundations/12-tensor-operations/tests/test_operations.py) tests passed with and without site packages. The demonstrations, comparisons, two figures, Black, Ruff and pip check passed. No dependencies were installed. No training, GPU execution, live traffic or Java deployment was involved. No local blockers remain.
- **Stopping point** · Completed Tensor Operations. Continue with [Phase 01 · Lesson 13](ROADMAP.md#phase-01), Numerical Stability. The Phase 00 assessment remains pending.

### [01/13 · Numerical Stability](01-math-foundations/13-numerical-stability/README.md)

Run from the learning project root in Windows PowerShell. The reference examples compute in memory. All [optional comparison packages](01-math-foundations/13-numerical-stability/requirements.txt) were already available in the project environment.

```powershell
$lab = '.\01-math-foundations\13-numerical-stability'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\13-numerical-stability'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\numerical.py"
node --no-warnings "$ref\code\numerical.ts"
& $python -B -S "$lab\main.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [lesson page](https://aiengineeringfromscratch.com/learn/math-foundations/numerical-stability), [phase order](https://aiengineeringfromscratch.com/phase/math-foundations), [repository directory](https://github.com/rohitg00/ai-engineering-from-scratch/tree/main/phases/01-math-foundations/13-numerical-stability), local English notes, phase overview, Python, TypeScript, Julia and the debugging prompt. The pinned English file was unavailable through the web reader. No standalone reference tests were present. Python and TypeScript exited successfully. Both intentionally flag an incorrect derivative. Julia was unavailable on PATH.
- Built [floating-point experiments](01-math-foundations/13-numerical-stability/precision.py) for four formats. The gap above one in float32 was 1.19209e-7, with a lost half step of 5.96046e-8. Fixed the handling of out-of-range integers at the FP16 conversion and covered both numeric input types. The raw float32 variance for consecutive readings starting at one million was -65,536. Welford gave 0.66666669. Starting at one hundred million, conversion mapped all three readings to one value before accumulation.
- Implemented [shifted probabilities and log losses](01-math-foundations/13-numerical-stability/stable.py). Direct NumPy float32 returned NaNs for offsets 100 and -120. At -105 the finite direct probabilities were (0, 0, 1) while the shifted winner had probability 0.665241. Two scores of 1e16 retained a loss of 0.693147181 with the shifted formula. For the rare target at (1000, -1000), the stored probability was zero and the logit-based loss was 2000.
- Checked [eleven derivatives](01-math-foundations/13-numerical-stability/gradients.py) of a 3 by 2 affine map. The largest absolute difference from centered differences at step 1e-5 was 4.513e-11. The injected error was detected at coordinate zero. [PyTorch autograd and gradcheck](01-math-foundations/13-numerical-stability/compare.py) agreed. Seven categorical examples differed from PyTorch by at most 5.551e-17 in the printed results. The [step study](01-math-foundations/13-numerical-stability/outputs/gradient-check.png) showed rising error at very small steps.
- The [scaling study](01-math-foundations/13-numerical-stability/outputs/loss-scaling.png) counted 2,430 zero gradients out of 10,000 before scaling and zero after scaling by 1,024. All 20,000 conversions agreed with NumPy. Actual CPU differentiation across an FP16 cast restored 1.001171768e-8 after scaling. The demonstration skipped an overflowing update, distinguished value and norm clipping and compared repeated transformations with and without row normalization.
- All 50 [precision](01-math-foundations/13-numerical-stability/tests/test_precision.py), [stability](01-math-foundations/13-numerical-stability/tests/test_stable.py) and [gradient](01-math-foundations/13-numerical-stability/tests/test_gradients.py) tests passed with and without site packages. [Application](01-math-foundations/13-numerical-stability/main.py), library checks, two figures, Black, Ruff and pip check succeeded. Added a [debugging guide](01-math-foundations/13-numerical-stability/outputs/prompt-numerical-debugger.md). No new dependencies, GPU benchmark, full AMP training run, live input or Java deployment. No local blockers remain.
- **Stopping point** · Completed Numerical Stability. Continue with [Phase 01 · Lesson 14](ROADMAP.md#phase-01), Norms and Distances. The Phase 00 assessment remains pending.

### [01/14 · Norms and Distances](01-math-foundations/14-norms-and-distances/README.md)

Run from the learning project root in Windows PowerShell. The [comparison and plotting dependencies](01-math-foundations/14-norms-and-distances/requirements.txt) were already installed. The two reference scripts run in memory.

```powershell
$lab = '.\01-math-foundations\14-norms-and-distances'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\14-norms-and-distances'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\distances.py"
node --no-warnings "$ref\code\distances.ts"
& $python -B -S "$lab\main.py"
& $python -B -S "$lab\minhash.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed indexed text for the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/norms-and-distances) and [phase order](https://aiengineeringfromscratch.com/phase/math-foundations). Direct web access to the lesson, [repository folder](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances) and pinned English notes was unavailable. Read the phase instructions, English notes, Python, TypeScript and selection prompt in the local reference. There were no standalone reference tests. Both example runs succeeded. Their generated inputs differed. In L1, L2, cosine and maximum order, Python returned point 0 four times and TypeScript returned points 1, 0, 5 and 4.
- Built an [exact incident search](01-math-foundations/14-norms-and-distances/main.py) and [scoring functions](01-math-foundations/14-norms-and-distances/distances.py). Six fixed records yielded six different winners. L1 chose A, L2 chose B, maximum chose E, cosine chose C, Mahalanobis chose D and raw dot product chose F. After unit normalization, cosine, L2 and dot all returned C D B A E F. The [distance contours](01-math-foundations/14-norms-and-distances/outputs/neighbors.png) compare the geometry. The covariance factor uses a separate calibration set. Zero directions and degenerate covariance raise errors.
- The [set, text and distribution examples](01-math-foundations/14-norms-and-distances/comparisons.py) gave Jaccard 0.4, one edit, forward and reverse KL of 0.368064 and 0.510826 nats, and transport costs of two bins and one bin. The two-bin shift measured 20 ms on the physical grid. The [regularization comparison](01-math-foundations/14-norms-and-distances/outputs/regularization.png) gave (2, 0) for L1 and (1.5, 0.25) for squared L2.
- Built [MinHash](01-math-foundations/14-norms-and-distances/minhash.py) over 100 synthetic sets. Across 4,950 pairs, observed [RMSE](01-math-foundations/14-norms-and-distances/outputs/minhash-error.png) fell from 0.04234 at 50 permutations to 0.03229 at 100 and 0.02239 at 200. Added a [metric selection guide](01-math-foundations/14-norms-and-distances/outputs/prompt-distance-chooser.md).
- The [CPU comparison](01-math-foundations/14-norms-and-distances/compare.py) found maximum gaps of 1.78e-15 for 640 Lp cases and 4.44e-15 for 70 Mahalanobis cases. Cosine, Jaccard, KL, uneven-grid transport, Lasso and Ridge checks passed. Raw L2, dot and cosine retrieved the correct synthetic group in 32, 30 and 32 of 32 queries respectively. All normalized top-five orders agreed with NumPy in 64 dimensions.
- All 52 [geometry and search](01-math-foundations/14-norms-and-distances/tests/test_distances.py) and [comparison](01-math-foundations/14-norms-and-distances/tests/test_comparisons.py) tests passed with and without site packages. Three figures, Black, Ruff and pip check succeeded. No real embeddings, approximate vector index, production traffic or Java deployment were used. No local blockers remain.
- **Stopping point** · Completed Norms and Distances. Continue with [Phase 01 · Lesson 15](ROADMAP.md#phase-01), Statistics for ML. The Phase 00 assessment remains pending.

### [01/15 · Statistics for ML](01-math-foundations/15-statistics-for-ml/README.md)

Run from the learning project root in Windows PowerShell. Both reference demos compute in memory. The [comparison and plotting packages](01-math-foundations/15-statistics-for-ml/requirements.txt) were already available.

```powershell
$lab = '.\01-math-foundations\15-statistics-for-ml'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\15-statistics-for-ml'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\statistics.py"
node --no-warnings "$ref\code\statistics.ts"
& $python -B -S "$lab\main.py"
& $python -B -S "$lab\experiments.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the indexed [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/statistics-for-ml?lang=ar), [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations), local phase overview, [pinned lesson](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml), English notes, Python, TypeScript and testing guide. Direct web access to the English lesson and pinned GitHub paths was unavailable. The reference had no standalone tests. Both demos exited successfully and reported a paired change of +0.022 with a t statistic of -16.5 from the reverse subtraction. The local lab consistently uses B minus A.
- Built [descriptive statistics](01-math-foundations/15-statistics-for-ml/descriptive.py), [association plots](01-math-foundations/15-statistics-for-ml/outputs/association.png), [inference](01-math-foundations/15-statistics-for-ml/inference.py) and [distribution tails](01-math-foundations/15-statistics-for-ml/tails.py). The five-request sample gave a mean of 40 ms, median of 22 ms, IQR of 2 ms and interpolated P95 of 94.4 ms. Calculated sample covariance, Pearson and tied-rank Spearman. Compared one-sample, paired and Welch designs, chi-square goodness of fit, effect sizes and multiple-test correction.
- The [service comparison](01-math-foundations/15-statistics-for-ml/main.py) measured a mean change of -2 ms across eight synthetic matched workloads. The paired t statistic was -2.8284 with seven degrees of freedom and p = 0.0254636. The 95% interval was [-3.672, -0.328] ms. A [whole-pair bootstrap](01-math-foundations/15-statistics-for-ml/resampling.py) with 10,000 draws gave [-3.250, -0.750] ms. [Both intervals](01-math-foundations/15-statistics-for-ml/outputs/paired-bootstrap.png) exclude zero but leave the example 3 ms saving target uncertain.
- The [A/B experiments](01-math-foundations/15-statistics-for-ml/experiments.py) used 1,000 repetitions per condition. With a true -3 ms shift and SD of 10 ms, power rose from 0.155 at 25 units per group to 0.863 at 200. The observed SD of [sample means](01-math-foundations/15-statistics-for-ml/outputs/sample-means.png) was 6.67 ms for groups of 36 exponential draws. Holding a -0.2 ms estimate and 2 ms SD fixed gave p = 0.694795 at 16 pairs and 0.0000662338 at 1,600 pairs.
- [NumPy and SciPy checks](01-math-foundations/15-statistics-for-ml/compare.py) covered 60 datasets, 180 t tests and intervals, 99 Student tails, 27 critical values, 20 count tests and 160 chi-square tails. The maximum absolute p-value difference for the mean tests was 4.09e-14. All 10,000 shared-index bootstrap means matched NumPy exactly.
- All 57 distinct [summary](01-math-foundations/15-statistics-for-ml/tests/test_descriptive.py), [inference](01-math-foundations/15-statistics-for-ml/tests/test_inference.py) and [simulation](01-math-foundations/15-statistics-for-ml/tests/test_resampling.py) tests passed with and without site packages. Generated three plots and a [testing guide](01-math-foundations/15-statistics-for-ml/outputs/skill-statistical-testing.md). Black, Ruff and pip check passed. No live traffic, trained model, Java deployment or real release decision was involved. No local blockers remain.
- **Stopping point** · Completed Statistics for ML. Continue with [Phase 01 · Lesson 16](ROADMAP.md#phase-01), Sampling Methods. The Phase 00 assessment remains pending.

### [01/16 · Sampling Methods](01-math-foundations/16-sampling-methods/README.md)

Run from the learning project root in Windows PowerShell. The [optional dependencies](01-math-foundations/16-sampling-methods/requirements.txt) were installed previously. The reference Python run with site packages enabled wrote its relative figure in the learning project. That output is preserved in the ignored lesson cache. The second Python command skips the optional reference plot.

```powershell
$lab = '.\01-math-foundations\16-sampling-methods'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\16-sampling-methods'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\sampling.py"
& $python -I -B -S -X utf8 "$ref\code\sampling.py"
node --no-warnings "$ref\code\sampling.ts"
& $python -B -S "$lab\main.py"
& $python -B -S "$lab\experiments.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the indexed [lesson text](https://aiengineeringfromscratch.com/learn/math-foundations/sampling-methods), [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations), [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods), local phase notes, English lesson, three implementations and strategy guide. Direct web access to the lesson and pinned GitHub paths was unavailable. No standalone reference tests were present. Python and TypeScript exited successfully. Julia was unavailable on PATH. The English notes specify longer token runs and a different two-dimensional target from the shorter demos.
- Built [direct draws, rejection, integration and weighting](01-math-foundations/16-sampling-methods/sampling.py). The [service replay](01-math-foundations/16-sampling-methods/main.py) overrepresented slow calls. The raw mean was 69.856 ms. Ordinary and self-normalized estimates were 30.111 and 30.015 ms for a 30 ms target. A fixed allocation gave 30.092 ms. The [density check](01-math-foundations/16-sampling-methods/outputs/densities.png) found a Cauchy median of -0.0050 and Beta acceptance of 0.4034 against 0.4069 expected.
- The [experiments](01-math-foundations/16-sampling-methods/experiments.py) estimated pi as 3.13784. [Integration RMSE](01-math-foundations/16-sampling-methods/outputs/integration-error.png) across 32 seeds fell from 0.034402 with 1,000 draws to 0.002735 with 100,000. At 100 draws, the SD over 400 estimates fell from 0.103207 to 0.001963 with stratification.
- Implemented [Metropolis and Gibbs](01-math-foundations/16-sampling-methods/chains.py). The [three proposal scales](01-math-foundations/16-sampling-methods/outputs/chain-mixing.png) produced acceptance rates of 0.9343, 0.2944 and 0.0290. The smallest step visited the x greater than y region only 0.12% of the time, versus 50% by symmetry. Gibbs gave 48.80% on that target and a correlation of 0.8032 on the Gaussian check.
- [Token policies and gradient paths](01-math-foundations/16-sampling-methods/decoding.py) used ten fixed logits, [five sequences of 20 tokens per setting](01-math-foundations/16-sampling-methods/outputs/token-sequences.txt), Gaussian reparameterization, Gumbel-max and a straight-through comparison. Added a [strategy guide](01-math-foundations/16-sampling-methods/outputs/skill-sampling-strategy.md). The [library checks](01-math-foundations/16-sampling-methods/compare.py) compared three functions at 999 points each, 400 decoding distributions and 4,000 shared draws. PyTorch agreed on 40 Gaussian cases and 80 relaxed gradient checks.
- All 57 distinct [sampling](01-math-foundations/16-sampling-methods/tests/test_sampling.py), [chain](01-math-foundations/16-sampling-methods/tests/test_chains.py) and [decoding](01-math-foundations/16-sampling-methods/tests/test_decoding.py) tests passed with and without site packages. Generated three plots. Black, Ruff and pip check passed. No real model training, live service, GPU run or Java deployment. Single-chain diagnostics are illustrative. No local blockers remain.
- **Stopping point** · Completed Sampling Methods. Continue with [Phase 01 · Lesson 17](ROADMAP.md#phase-01), Linear Systems. The Phase 00 assessment remains pending.

### [01/17 · Linear Systems](01-math-foundations/17-linear-systems/README.md)

Run from the learning project root in Windows PowerShell. All [optional dependencies](01-math-foundations/17-linear-systems/requirements.txt) were already available in the learning environment.

```powershell
$lab = '.\01-math-foundations\17-linear-systems'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\17-linear-systems'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -X utf8 "$ref\code\linear_systems.py"
node --no-warnings "$ref\code\linear_systems.ts"
& $python -B -S "$lab\main.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\benchmark.py"
& $python -B "$lab\figures.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Checked the [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations), [indexed lesson excerpt](https://aiengineeringfromscratch.com/lesson?path=phases%2F01-math-foundations%2F17-linear-systems), local phase instructions and the [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems) including English notes, three implementations and the solver guide. The direct lesson and pinned GitHub URLs were unavailable through the web reader. No standalone upstream tests were present. Python and TypeScript exited successfully. Julia was unavailable on PATH. The reference Python CG demo ended at 50 steps with residual 0.0245, above the requested tolerance.
- Built [rank classification, pivoted elimination, LU and Cholesky](01-math-foundations/17-linear-systems/systems.py). The [batch model](01-math-foundations/17-linear-systems/main.py) separated 5 ms setup and 3 ms per item. Duplicate measurements demonstrated infinite and inconsistent cases. Four noisy timings gave [costs of 5.5 and 2.9](01-math-foundations/17-linear-systems/outputs/batch-fit.png) with squared error 0.70 and a residual perpendicular to both columns.
- The [fit and iteration module](01-math-foundations/17-linear-systems/fitting.py) covers QR, normal equations, ridge, a one-row pseudoinverse, a small condition diagnostic and CG with a recomputed residual. Verified the reference example against NumPy. Its correct slope is 1.6 with intercept 1.5. A [0.01 ms timing change](01-math-foundations/17-linear-systems/outputs/sensitivity.png) shifted the setup estimate by 0.005 ms for separated workloads and by 1 ms for nearly equal workloads.
- [Library comparisons](01-math-foundations/17-linear-systems/compare.py) verified 100 SPD cases, the 3-by-3 pivoting example, 50-by-5 regression with a maximum coefficient difference of 5.11e-15, eight ridge fits and minimum-norm solutions. Dense CG reached residual 5.930e-09 in 21 steps. Sparse CG reached 8.337e-09 in 17 steps. The [benchmark](01-math-foundations/17-linear-systems/benchmark.py) measured [three solvers at four sizes](01-math-foundations/17-linear-systems/outputs/timings.csv). At size 500 the [median times](01-math-foundations/17-linear-systems/outputs/benchmark.png) were 6363.00 ms for Python LU, 3400.69 ms for Python Cholesky and 16.96 ms for NumPy solve. The [solver guide](01-math-foundations/17-linear-systems/outputs/solver-guide.md) records selection criteria and limitations.
- All 55 distinct [direct](01-math-foundations/17-linear-systems/tests/test_systems.py) and [fitting](01-math-foundations/17-linear-systems/tests/test_fitting.py) tests passed with and without site packages. Generated three plots with the [figure script](01-math-foundations/17-linear-systems/figures.py). Black, Ruff and pip check passed. The data are synthetic. No live service, GPU run or Java deployment. No local blockers remain.
- **Stopping point** · Completed Linear Systems. Continue with [Phase 01 · Lesson 18](ROADMAP.md#phase-01), Convex Optimization. The Phase 00 assessment remains pending.

### [01/18 · Convex Optimization](01-math-foundations/18-convex-optimization/README.md)

Run from the learning project root in Windows PowerShell. All [optional dependencies](01-math-foundations/18-convex-optimization/requirements.txt) were already available in the project environment.

```powershell
$lab = '.\01-math-foundations\18-convex-optimization'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\18-convex-optimization'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B -S -X utf8 "$ref\code\convex.py"
node --no-warnings "$ref\code\convex.ts"
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations), [indexed lesson excerpt](https://aiengineeringfromscratch.com/learn/math-foundations/convex-optimization), local phase instructions and [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization) including English notes, three implementations and the checker guide. Direct web access to the lesson and pinned GitHub paths was unavailable. Python and TypeScript exited successfully. Julia was unavailable on PATH. No standalone upstream tests were present.
- [Curvature checks](01-math-foundations/18-convex-optimization/curvature.py) distinguished a [chord counterexample](01-math-foundations/18-convex-optimization/outputs/chords.png) from a proof. The seeded search missed a narrow peak in 2,000 trials. A targeted midpoint gap was 1. The [batch fit](01-math-foundations/18-convex-optimization/main.py) recovered costs 5.5 and 2.9 with SSE 0.700 in one Newton step. Independent columns give a positive definite Hessian everywhere for this fit.
- [Gradient descent and damped Newton](01-math-foundations/18-convex-optimization/solvers.py) used a shared objective threshold on five quadratic systems. [Gradient descent](01-math-foundations/18-convex-optimization/outputs/descent.png) took 684 and 1,375 updates for curvature ratios 50 and 100. Newton needed one per quadratic. [Counts](01-math-foundations/18-convex-optimization/outputs/iterations.csv) record five scales. The nonquadratic valley needed 21 updates and seven halvings. Two starting points in the tilted double well reached different stationary minima.
- [Lagrange multipliers, KKT conditions and dual bounds](01-math-foundations/18-convex-optimization/constraints.py) certified allocation (2, 1), cost 5 and multiplier 2 at a cap of four. At ten the cap left one unused unit. [Projected gradients](01-math-foundations/18-convex-optimization/outputs/projections.png) approached a corner for the L1 example and a smooth boundary for L2. Added a [convexity checklist](01-math-foundations/18-convex-optimization/outputs/convexity-checklist.md).
- [Independent comparisons](01-math-foundations/18-convex-optimization/compare.py) checked 100 gradient, Hessian and spectrum cases with PyTorch and NumPy, 42 SciPy budget fits and eight norm projections. Analytical constraint Jacobians resolved a line-search failure. A floating-point eigenvalue test was corrected to use a tolerance. All 51 distinct [solver](01-math-foundations/18-convex-optimization/tests/test_curvature.py) and [constraint](01-math-foundations/18-convex-optimization/tests/test_constraints.py) tests passed both with and without site packages. [Plots](01-math-foundations/18-convex-optimization/figures.py), Black, Ruff and pip check passed. Examples use synthetic inputs on CPU. No network training, GPU tests or live backend. No open local issues.
- **Stopping point** · Completed Convex Optimization. Continue with [Phase 01 · Lesson 19](ROADMAP.md#phase-01), Complex Numbers for AI. The Phase 00 assessment remains pending.

### [01/19 · Complex Numbers for AI](01-math-foundations/19-complex-numbers/README.md)

Run from the learning project root in Windows PowerShell. All [optional packages](01-math-foundations/19-complex-numbers/requirements.txt) were already installed locally. Both reference programs normally write a guide next to their source. The commands below suppress that call in memory and leave the reference files unchanged.

```powershell
$lab = '.\01-math-foundations\19-complex-numbers'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations\19-complex-numbers'
$python = '.\.venv\Scripts\python.exe'
$pySource = Get-Content -Raw -Encoding UTF8 "$ref\code\complex_numbers.py"
$tsSource = Get-Content -Raw -Encoding UTF8 "$ref\code\complex_numbers.ts"
if (($pySource.Split('    write_skill_output()').Length -ne 2) -or ($tsSource.Split('writeSkillOutput();').Length -ne 2)) { throw "Review the demo entry points." }
$pySource.Replace('    write_skill_output()', '') | & $python -I -B -S -X utf8 -
"Python demo exit $LASTEXITCODE"
$tsSource.Replace('writeSkillOutput();', '') | node --no-warnings --input-type=module-typescript -
"TypeScript demo exit $LASTEXITCODE"
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations), [English GitHub lesson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/19-complex-numbers/docs/en.md), phase instructions and [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/19-complex-numbers) including both implementations and the arithmetic guide. Direct web access to the lesson and pinned GitHub URLs was unavailable. No standalone reference tests were present. The Python and TypeScript numerical demos both returned magnitudes 16 and 8 with real reconstruction error 7.33e-15 and exited successfully.
- Built [two-coordinate arithmetic](01-math-foundations/19-complex-numbers/plane.py) including [multiplication and division](01-math-foundations/19-complex-numbers/outputs/arithmetic.png), conjugation, polar form, Euler's formula, roots and powers. The [demo](01-math-foundations/19-complex-numbers/main.py) agreed with matrix rotation on 100 point-angle pairs. [Twelve turns](01-math-foundations/19-complex-numbers/outputs/orbit.csv) closed within 1.110e-15. The [eight-root sum](01-math-foundations/19-complex-numbers/outputs/turns.png) had magnitude 5.979e-16.
- [Signal and feature rotations](01-math-foundations/19-complex-numbers/rotations.py) recovered the synthetic 32-sample signal with full complex error 5.601e-16. A [circular delay](01-math-foundations/19-complex-numbers/outputs/phase-delay.png) changed bin 3 phase by -33.75 degrees while magnitudes agreed within 3.553e-15. Fixed query and key pairs at positions (1, 3) and (6, 8) both gave a raw score of -3. Added a [quick reference](01-math-foundations/19-complex-numbers/outputs/complex-arithmetic.md).
- [Independent checks](01-math-foundations/19-complex-numbers/compare.py) covered 3,500 Python arithmetic cases, 60 NumPy signals in both directions and 100 PyTorch CPU position and rotation cases. The largest forward transform gap was 1.422e-14. All 47 distinct [arithmetic](01-math-foundations/19-complex-numbers/tests/test_plane.py) and [rotation](01-math-foundations/19-complex-numbers/tests/test_rotations.py) tests passed with and without site packages. [Plots and orbit data](01-math-foundations/19-complex-numbers/figures.py), Black, Ruff and pip check passed. No real audio, GPU, model training or deployment. No open local issues.
- **Stopping point** · Completed Complex Numbers for AI. Continue with [Phase 01 · Lesson 20](ROADMAP.md#phase-01), The Fourier Transform. The Phase 00 assessment remains pending.

### [01/20 · The Fourier Transform](01-math-foundations/20-fourier-transform/README.md)

Run from the learning project root in Windows PowerShell. All [optional packages](01-math-foundations/20-fourier-transform/requirements.txt) were present. The reference demos normally write an analysis guide. The commands below omit only the final writer calls from the in-memory copies.

```powershell
$lab = '.\01-math-foundations\20-fourier-transform'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations'
$python = '.\.venv\Scripts\python.exe'
$refLab = "$ref\20-fourier-transform"
$pySource = Get-Content -Raw -Encoding UTF8 "$refLab\code\fourier.py"
$tsSource = Get-Content -Raw -Encoding UTF8 "$refLab\code\fourier.ts"
if ([regex]::Matches($pySource, '(?m)^    write_prompt_output\(\)\r?$').Count -ne 1 -or [regex]::Matches($tsSource, '(?m)^writePromptOutput\(\);\r?$').Count -ne 1) { throw "Review the demo entry points." }
$pySource.Replace('    write_prompt_output()', '') | & $python -I -B -S -X utf8 -
"Python demo exit $LASTEXITCODE"
$tsSource.Replace('writePromptOutput();', '') | node --no-warnings --input-type=module-typescript -
"TypeScript demo exit $LASTEXITCODE"
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Read the [course page](https://aiengineeringfromscratch.com/learn/math-foundations/fourier-transform) as Markdown, the [phase index](https://aiengineeringfromscratch.com/phase/math-foundations), the [GitHub lesson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/20-fourier-transform/docs/en.md) and the [pinned local reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform) including the phase instructions, all three implementations and the analysis guide. The site matched the pinned lesson text. The pinned GitHub URL was unavailable through the web reader. No separate upstream tests were present. The Python and TypeScript demos exited with code 0, recovered the 5 Hz tone and gave DFT to FFT component gaps of 6.02e-14 and 6.48e-14. Julia was unavailable on PATH. Its implementation was reviewed only.
- Built [direct and fast transforms](01-math-foundations/20-fourier-transform/fourier.py), their inverses, linear and circular convolution, [one-sided amplitudes and short frames](01-math-foundations/20-fourier-transform/spectrum.py). The [service demo](01-math-foundations/20-fourier-transform/main.py) recovered [2 Hz at 8 ms and 5 Hz at 3 ms](01-math-foundations/20-fourier-transform/outputs/latency.png) around a mean of 100 ms. The [complex bins](01-math-foundations/20-fourier-transform/outputs/spectrum.csv) gave a fast inverse gap of 2.842e-14 and centered energy of 2,336 in both domains. With noise the two largest nonconstant bins remained at 2 and 5 Hz.
- Verified cosine aliasing and the sine sign change, [four tapers](01-math-foundations/20-fourier-transform/outputs/windows.png), zero padding, Parseval and a wraparound example. A [reversed signal](01-math-foundations/20-fourier-transform/outputs/order.png) preserved global magnitudes within 2.220e-15 and exchanged the first and last frame peaks. The [benchmark](01-math-foundations/20-fourier-transform/benchmark.py) measured [median times](01-math-foundations/20-fourier-transform/outputs/timings.csv) of 1,295.242 and 10.440 ms for 2,048 samples, a [124.1-fold ratio](01-math-foundations/20-fourier-transform/outputs/timing.png) on this run. Added a [spectral analysis checklist](01-math-foundations/20-fourier-transform/outputs/spectral-analysis.md).
- [Independent comparisons](01-math-foundations/20-fourier-transform/compare.py) passed for NumPy lengths 1 through 64, 64 SciPy convolutions, four windowed spectra, six CPU PyTorch STFT matrices and 512 by 512 position scores. The largest STFT gap was 4.374e-15. All 49 distinct [transform](01-math-foundations/20-fourier-transform/tests/test_fourier.py) and [measurement](01-math-foundations/20-fourier-transform/tests/test_spectrum.py) tests passed with and without site packages. [Figures](01-math-foundations/20-fourier-transform/figures.py), Black, Ruff and pip check passed. No live service, real audio, model training, GPU or deployment. No open local issues.
- **Stopping point** · Completed The Fourier Transform. Continue with [Phase 01 · Lesson 21](ROADMAP.md#phase-01), Graph Theory for ML. The Phase 00 assessment remains pending.

### [01/21 · Graph Theory for ML](01-math-foundations/21-graph-theory/README.md)

Run from the learning project root in Windows PowerShell. The [optional dependencies](01-math-foundations/21-graph-theory/requirements.txt) were already installed. The two upstream numerical demos contain no file writers. Run Python in isolated mode without bytecode and stream TypeScript to Node from the reference.

```powershell
$lab = '.\01-math-foundations\21-graph-theory'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B "$ref\21-graph-theory\code\graph_theory.py"
"Python demo exit $LASTEXITCODE"
Get-Content -Raw -Encoding UTF8 "$ref\21-graph-theory\code\graph_theory.ts" | node --no-warnings --input-type=module-typescript -
"TypeScript demo exit $LASTEXITCODE"
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- Reviewed the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/graph-theory), [phase index](https://aiengineeringfromscratch.com/phase/math-foundations), [online repository lesson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/21-graph-theory/docs/en.md) and [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/21-graph-theory) including the phase instructions, English notes, Python, TypeScript and analysis guide. The pinned web URL was unavailable, so the exact revision was read locally. No separate upstream software tests were present. Both demos exited with code 0. Both found three zero modes on the disconnected graph and a second eigenvalue of 0.2984 on the two-clique example. Their labels were reversed for the same partition.
- Built [an adjacency map, traversals, shortest routes and PageRank](01-math-foundations/21-graph-theory/graph.py). On the [six-relay demo](01-math-foundations/21-graph-theory/main.py), the [minimum-hop route](01-math-foundations/21-graph-theory/outputs/routes.png) took three hops costing 18 ms. The minimum-cost route took five hops costing 7 ms. The four-page ranking preserved total mass despite a dangling node.
- Derived the [Laplacian](01-math-foundations/21-graph-theory/outputs/matrices.png), implemented [Jacobi rotations and a two-way sign cut](01-math-foundations/21-graph-theory/spectral.py), and checked [components and eigenvalues](01-math-foundations/21-graph-theory/outputs/connectivity.csv) as cross links increased from zero to three. With one bridge, [algebraic connectivity](01-math-foundations/21-graph-theory/outputs/connectivity.png) was 0.438447. [Synchronous messages](01-math-foundations/21-graph-theory/messages.py) carried a value of 2/3 to node 3 after [two rounds](01-math-foundations/21-graph-theory/outputs/messages.png). Added an [algorithm guide](01-math-foundations/21-graph-theory/outputs/graph-analysis.md).
- [Independent checks](01-math-foundations/21-graph-theory/compare.py) covered 60 random graphs, 30 random symmetric spectra, 32 PyTorch CPU layer outputs and 720 consistent relabelings. On the [34-node public network](01-math-foundations/21-graph-theory/outputs/degrees.png) the sign cut agreed with 32 recorded memberships using unit links and 33 using interaction strengths. All 53 [graph](01-math-foundations/21-graph-theory/tests/test_graph.py) and [learning](01-math-foundations/21-graph-theory/tests/test_learning.py) tests passed with and without site packages. [Figures](01-math-foundations/21-graph-theory/figures.py), Black, Ruff and pip check passed. Scope includes a two-way spectral split and fixed feature maps. No model training, GPU, live service or deployment. No open local issues.
- **Stopping point** · Completed Graph Theory for ML. Continue with [Phase 01 · Lesson 22](ROADMAP.md#phase-01), Stochastic Processes. The Phase 00 assessment remains pending.

### [01/22 · Stochastic Processes](01-math-foundations/22-stochastic-processes/README.md)

Run from the learning project root in Windows PowerShell. The optional [lab packages](01-math-foundations/22-stochastic-processes/requirements.txt) were present. The reference Python program was inspected for side effects and run in isolated mode with bytecode disabled. Only the project environment received the [review dependencies](01-math-foundations/summary-requirements.txt).

```powershell
$lab = '.\01-math-foundations\22-stochastic-processes'
$phase = '.\01-math-foundations'
$ref = '..\ai-engineering-from-scratch\phases\01-math-foundations'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B "$ref\22-stochastic-processes\code\stochastic.py"
"Python demo exit $LASTEXITCODE"
& $python -B -S "$lab\main.py"
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
.\.venv\Scripts\python.exe -B -m pip --disable-pip-version-check install --no-cache-dir --only-binary=:all: reportlab pypdf
.\.venv\Scripts\python.exe -B -m pip --disable-pip-version-check install --no-cache-dir --only-binary=:all: resvg-py
& $python -B "$phase\build_summary.py"
& $python -B -m black --check --no-cache --workers 1 $lab "$phase\build_summary.py"
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab "$phase\build_summary.py"
& $python -B -m pip check
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
```

- Checked the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/stochastic-processes), phase instructions and [online notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/22-stochastic-processes/docs/en.md). Read the pinned [notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/docs/en.md), [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/code/stochastic.py), [Julia](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/code/stochastic.jl) and [output guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes/outputs/prompt-stochastic-process-advisor.md) from the local read-only reference. The pinned online view was unavailable. There were no reference software tests. Python exited with code 0. Its 10,000 walks of length 1,000 had endpoint SD 31.63 and its two-tone signal retained correlation 0.2891 at step 100. Julia was unavailable on PATH and was reviewed only.
- Implemented [finite chains](01-math-foundations/22-stochastic-processes/chain.py) with row validation, exact distribution updates, fixed-point iteration, worst-start TV, sampled paths and word transitions. The [service demo](01-math-foundations/22-stochastic-processes/main.py) compares two 25% slow rates. Equilibrium four-slow windows have probabilities 0.390625% and 8.575%. The observed rates were 0.4490% and 8.6903%. The [two starts](01-math-foundations/22-stochastic-processes/outputs/service.png) both reach TV at most 0.01 by step nine. Recorded [probabilities](01-math-foundations/22-stochastic-processes/outputs/probabilities.csv) and a [process guide](01-math-foundations/22-stochastic-processes/outputs/process-guide.md).
- Built [walks, Brownian increments, Langevin dynamics, Metropolis sampling, annealing and diffusion](01-math-foundations/22-stochastic-processes/processes.py). The [walk](01-math-foundations/22-stochastic-processes/outputs/walks.png) endpoint RMS was 97.516 after 10,000 steps. Brownian endpoint variance was 1.0273 at time one. Raising temperature changed [barrier crossings](01-math-foundations/22-stochastic-processes/outputs/wells.png) from 0 to 199 to 318 in the seeded traces. Two MH chains placed 48.49% and 49.80% of retained updates left of zero. At [diffusion step 100](01-math-foundations/22-stochastic-processes/outputs/diffusion.png), gain was 0.273374. RMSE fell from 1.1737 to 0.2090 with a known frequency. Subtracting recorded noise gave 1.5050e-15 using simulator-only information.
- Fixed a draw-order difference in [the comparison](01-math-foundations/22-stochastic-processes/compare.py). NumPy checked 52 chains with a maximum equilibrium discrepancy of 1.018e-13, 40 paths and a frequency projection. PyTorch CPU checked 81 derivatives and 100 diffusion updates with maximum diffusion discrepancy 1.554e-15. All 46 [chain](01-math-foundations/22-stochastic-processes/tests/test_chain.py) and [process](01-math-foundations/22-stochastic-processes/tests/test_processes.py) tests passed both with and without site packages. [Plot generation](01-math-foundations/22-stochastic-processes/figures.py), Black, Ruff and pip check passed. No learned reverse model, GPU run, live service or deployment. No unresolved local failures.
- **Phase review** · Completed 22 of 22 labs. Built the [illustrated review](01-math-foundations/SUMMARY.md) and [24-page PDF](01-math-foundations/SUMMARY.pdf) with a [local generator](01-math-foundations/build_summary.py). Checked all pages with Poppler, text extraction, bookmarks and internal navigation. The previous labs contribute 921 recorded tests to the phase total of 967.
- **Assessment** · Created the [100-point phase exam](01-math-foundations/exam/README.md), a [blank answer sheet](01-math-foundations/exam/attempt.md) and [synthetic project data](01-math-foundations/exam/data/telemetry.csv). Both phase exams remain pending. No solutions or scores have been issued.
- **Stopping point** · Math Foundations is complete. Resume at [Phase 02 · ML Fundamentals](ROADMAP.md#phase-02), Lesson 01 · What Is Machine Learning, in `02-ml-fundamentals/01-what-is-machine-learning/`. This lesson has not started.

### [02/01 · What Is Machine Learning](02-ml-fundamentals/01-what-is-machine-learning/README.md)

Run from the learning project root in Windows PowerShell. The working lab is `02-ml-fundamentals/01-what-is-machine-learning/`. Its [optional packages](02-ml-fundamentals/01-what-is-machine-learning/requirements.txt) were present. The route check and reference demo were reviewed for side effects and run with the project interpreter in isolated mode with bytecode disabled.

```powershell
$lab = '.\02-ml-fundamentals\01-what-is-machine-learning'
$ref = '..\ai-engineering-from-scratch\phases'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B "$ref\00-setup-and-tooling\01-dev-environment\code\verify.py" --route ml-foundations
"Route exit $LASTEXITCODE"
& $python -I -B "$ref\02-ml-fundamentals\01-what-is-machine-learning\code\ml_intro.py"
"Reference exit $LASTEXITCODE"
& $python -B -S "$lab\main.py"
"Demo exit $LASTEXITCODE"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- **Sources** · Reviewed the [phase index](https://aiengineeringfromscratch.com/phase/ml-fundamentals), [course page](https://aiengineeringfromscratch.com/learn/ml-fundamentals/what-is-machine-learning), [repository notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/02-ml-fundamentals/01-what-is-machine-learning/docs/en.md) and the local [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/01-what-is-machine-learning). The pinned web view was unavailable. Read the phase instructions, English notes, Python demo and problem framing guide locally. No separate upstream software tests were present. All 542 roadmap paths matched the learning folders and existed in the reference. The route check passed 3/3 with exit 0. Its generic next command points to Phase 01. The phase index and learning record both start Phase 02 here.
- **Reference run** · Exit 0. The full demo used 210 training and 90 test rows. Test accuracy was 96.7% versus random 46.7% and majority 43.3%. Distinct group means make distances informative while random guesses ignore the inputs. Reducing the gap from 2 to 0.5 lowered test accuracy to 64.4%. The three-class example gave 98.9%. The lesson excerpt uses fewer examples and a uniform random baseline. The script samples from training proportions.
- **Lab** · Covered learning setups, classification and regression, rules, splits, leakage, generalization, underfitting and overfitting. Derived the [class means](02-ml-fundamentals/01-what-is-machine-learning/centroid.py) and [decision boundary](02-ml-fundamentals/01-what-is-machine-learning/outputs/boundary.png). On [six rows](02-ml-fundamentals/01-what-is-machine-learning/examples/windows.csv), the fitted objective was 8 versus 14 using the first representatives. Both fit all labels. The [saved model](02-ml-fundamentals/01-what-is-machine-learning/outputs/six-minute-model.json) predicts slow at (3, 6). Adding one unusual normal observation and refitting changed the prediction to normal. Crossed classes shared a center and scored 50%.
- **Measurements** · [main.py](02-ml-fundamentals/01-what-is-machine-learning/main.py) exited 0. The balanced simulation scored 96.79% on training, 96.67% on validation and 59/60 or 98.33% on test. Random guessing scored 40%, the majority policy 50% and the queue rule 88.33%. The only miss was a false alarm at (4, 5). Across 20 [validation repeats](02-ml-fundamentals/01-what-is-machine-learning/outputs/validation.csv) per setting, gap two gave 82.25% with two signals. At width 32 the [comparison](02-ml-fundamentals/01-what-is-machine-learning/outputs/validation.png) gave 100% with all informative features and 81.58% with 30 noise features. Added a [problem framing guide](02-ml-fundamentals/01-what-is-machine-learning/outputs/problem-framing.md).
- **Verification** · [NumPy and scikit-learn](02-ml-fundamentals/01-what-is-machine-learning/compare.py) agreed with the Python model on the query, a tie, 1,200 generated predictions and Iris validation and test predictions. Iris scored 28/30 on each held-out split. Maximum observed center discrepancy was zero. All 38 distinct [classifier](02-ml-fundamentals/01-what-is-machine-learning/tests/test_centroid.py) and [experiment](02-ml-fundamentals/01-what-is-machine-learning/tests/test_experiments.py) tests passed with and without site packages. Figure generation, Black, Ruff and pip check passed. No unresolved local failures. No production service, live telemetry or Java deployment was run.
- **Stopping point** · Completed Phase 02, Lesson 01. Resume at [Phase 02 · Lesson 02](ROADMAP.md#phase-02), Linear Regression from Scratch, in `02-ml-fundamentals/02-linear-regression/`. Phase 00 and Phase 01 exams remain pending and ungraded.

### [02/02 · Linear Regression from Scratch](02-ml-fundamentals/02-linear-regression/README.md)

Run in Windows PowerShell from the learning project root. The lab is in `02-ml-fundamentals/02-linear-regression/`. The [optional packages](02-ml-fundamentals/02-linear-regression/requirements.txt) were already installed in the project environment. The reference program was checked for side effects and run without bytecode in isolated mode.

```powershell
$lab = '.\02-ml-fundamentals\02-linear-regression'
$ref = '..\ai-engineering-from-scratch\phases\02-ml-fundamentals'
$python = '.\.venv\Scripts\python.exe'
& $python -I -B "$ref\02-linear-regression\code\linear_regression.py"
"Reference exit $LASTEXITCODE"
& $python -B -S "$lab\main.py"
"Demo exit $LASTEXITCODE"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
& $python -B -m black --check --no-cache --workers 1 $lab
& $python -B -m ruff check --no-cache --select E4,E7,E9,F,I $lab
& $python -B -m pip check
```

- **Sources** · Reviewed the [phase](https://aiengineeringfromscratch.com/phase/ml-fundamentals), [lesson page](https://aiengineeringfromscratch.com/learn/ml-fundamentals/linear-regression), [online notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/02-ml-fundamentals/02-linear-regression/docs/en.md) and [pinned local reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/02-linear-regression) including phase instructions, English notes, Python, Julia, Rust and the regression guide. No separate reference software tests were present. Julia and rustc were unavailable on PATH and reviewed only. Python exited 0. Its 1,000-step line had slope 3.1433 and intercept 6.5432 versus the direct solution 3.0756 and 6.9853. The split demo reported test R-squared 0.9663. The library demo drew a different dataset.
- **Lab** · Built [mean squared loss, gradients, a direct solver, scaling and metrics](02-ml-fundamentals/02-linear-regression/regression.py). On [three rows](02-ml-fundamentals/02-linear-regression/examples/queue.csv), [main.py](02-ml-fundamentals/02-linear-regression/main.py) exited 0. The [first two updates](02-ml-fundamentals/02-linear-regression/outputs/training.csv) reduced MSE from 31 to 2.5 to 0.2044. At 100 updates the forecast for three waiting jobs was 10.999980 ms against 11 ms from the direct fit. [Learning rates](02-ml-fundamentals/02-linear-regression/outputs/learning.png) of 0.015, 0.15 and 0.45 produced MSE 5.21208, 0.000592762 and 863.18 at step 12.
- **Workload** · [Simulated independent requests](02-ml-fundamentals/02-linear-regression/experiments.py) with 140 training, 30 validation and 30 test rows. Standardizing before the first step at rate 0.15 yielded MSE 290.111 versus 7.79171e13 on raw counts and KiB. Validation RMSE was 9.2091 ms for the mean, 0.9267 ms for OLS and 1.1997 ms for Ridge. Selected [OLS in original units](02-ml-fundamentals/02-linear-regression/outputs/model.json) predicted 13.0585 ms at (3, 500). [Test requests](02-ml-fundamentals/02-linear-regression/outputs/residuals.csv) gave MAE 0.7037 ms, RMSE 0.8349 ms and R-squared 0.990807 against a training-mean baseline RMSE of 8.8260 ms.
- **Checks** · Degree five gave the lowest [validation error](02-ml-fundamentals/02-linear-regression/outputs/curves.csv) on one draw. Degree two recovered the clean curve most closely across 100 noisy fits. [NumPy and scikit-learn](02-ml-fundamentals/02-linear-regression/compare.py) matched six training snapshots and checked normal equations, Ridge scaling, polynomial predictions and metrics. Maximum service prediction gap was 2.132e-14 ms. All 40 distinct [numerical](02-ml-fundamentals/02-linear-regression/tests/test_regression.py) and [workload](02-ml-fundamentals/02-linear-regression/tests/test_workload.py) tests passed with and without site packages. [Figures](02-ml-fundamentals/02-linear-regression/outputs/diagnostics.png), [guide](02-ml-fundamentals/02-linear-regression/outputs/regression-guide.md), Black, Ruff and pip check were verified. No unresolved local failures. No live requests or Java deployment.
- **Stopping point** · Completed Phase 02, Lesson 02. Resume at [Phase 02 · Lesson 03](ROADMAP.md#phase-02), Logistic Regression & Classification, in `02-ml-fundamentals/03-logistic-regression/`. The two previous exams remain pending and ungraded.
