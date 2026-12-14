# 10 · Terminal & Shell

[Phase 00](../../ROADMAP.md#phase-00) · [Python CLI](main.py) · [PowerShell run](run_lab.ps1) · [Bash run](run_bash.sh) · [Tests](tests/test_main.py)

## 1. The problem

A reporting job expects 100 measurements. The producer stops just before epoch 4. A shell pipeline counts three rows and returns success. Publishing those three rows as a finished experiment would hide a failed run.

This lab reproduces the failure, checks the status of each process and validates the actual records. It uses a deterministic simulator so all runs can be compared without a model or GPU.

## 2. The concept

A **terminal** displays text and accepts input. A **shell** such as PowerShell or Bash reads commands, expands arguments and connects processes. The same terminal application can host different shells. A Python process handles the work and reports its own exit status to its parent.

| Action | PowerShell | Bash |
|---|---|---|
| Inspect the running shell version | `$PSVersionTable.PSVersion` | `printf '%s\n' "$BASH_VERSION"` |
| Show the current directory | `Get-Location` | `pwd` |
| List files, including hidden entries | `Get-ChildItem -Force` | `ls -la` |
| Find matching log lines | `Select-String -Pattern '^ERROR' events.log` | `grep '^ERROR' events.log` |
| Read the last three lines | `Get-Content metrics.log -Tail 3` | `tail -n 3 metrics.log` |
| Follow new entries | `Get-Content metrics.log -Tail 3 -Wait` | `tail -n 3 -f metrics.log` |
| Inspect an exit code immediately | `$LASTEXITCODE` for a native program | `$?` for the last command or pipeline |

The filenames in the table assume the log directory is current. Use **Ctrl+C** to interrupt a foreground log viewer. In interactive Bash, **Ctrl+R** searches history, **Ctrl+Z** suspends a foreground job, `jobs` lists jobs and `fg` resumes one in the foreground. PowerShell uses a different job system.

## 3. Under the hood

A native program has three standard streams and a separate exit status.

| Channel | Java equivalent | Purpose here |
|---|---|---|
| `stdin` (0) | `System.in` | Input to the summary process |
| `stdout` (1) | `System.out` | Exactly one metric per epoch |
| `stderr` (2) | `System.err` | Informational messages and errors |
| Exit code | `Process.waitFor()` result | 0 success, 1 rejected input, 2 invalid arguments, 3 simulated interruption |

The nonzero meanings are choices made by this program. An informational message on stderr can accompany a successful exit.

| Operator | Behavior |
|---|---|
| `>` | Write standard output to a file, replacing previous contents |
| `>>` | Append standard output |
| `2>` | Redirect diagnostic output |
| `2>&1` | Direct diagnostics to the current destination of standard output |
| `\|` | Feed output from one command into the next |
| `<` in Bash | Read standard input from a file. In PowerShell, pipe `Get-Content` instead. |

Bash pipes carry a stream of bytes. PowerShell cmdlets can pass objects with properties. [Get-LabLoss](shell_tools.ps1) receives text lines and emits numeric values. A native Python process still reads serialized input. Merging diagnostics into a file can be useful for a human investigation, but the strict metrics reader rejects the extra text.

## 4. Mathematics

An epoch usually represents one pass through training data. A loss measures error according to a chosen objective. The simulator uses a convenient sequence to make the output predictable. It does not fit a model.

For epoch index `e` starting at 1, define the displayed value `L(e) = 1 / e`, rounded to four decimal places.

| e | Calculation | Printed loss |
|---:|---|---:|
| 1 | 1 / 1 | 1.0000 |
| 2 | 1 / 2 | 0.5000 |
| 3 | 1 / 3 | 0.3333 |
| 100 | 1 / 100 | 0.0100 |

An interruption before epoch 4 yields `4 - 1 = 3` records. Coverage is `3 / 100 = 3%`. The summary also checks order because a duplicate epoch could conceal a missing record without changing the count. Real losses can rise as well as fall.

## 5. Visualization

```mermaid
flowchart LR
    A["Python simulator"] -->|stdout| B["metrics.log"]
    A -->|stderr| C["events.log"]
    A -->|exit status| D["Shell"]
    B -->|stdin| E["Python summary"]
    E -->|validated result| F["summary.txt"]
    E -->|exit status| D
    D --> G["Accept only a complete successful run"]
```

## 6. Build from scratch

[main.py](main.py) has two subcommands. `simulate` writes a metric, flushes it so a live viewer can see it and optionally sleeps between rows. `--fail-at 4` sends an error to stderr and returns 3 before writing row 4. `summarize` reads stdin once and checks the format, epoch sequence, finite loss and final count.

```python
print(f"epoch={epoch} loss={1 / epoch:.4f}", flush=True)
```

[run_lab.ps1](run_lab.ps1) starts the project interpreter in the background, samples its process by ID, waits for completion and checks its exit code. A timeout is scoped to the process it created. The script saves a summary with `Tee-Object` and runs a controlled interruption.

[run_bash.sh](run_bash.sh) captures `$?` and `PIPESTATUS` together before another command changes them. The [Bash helpers](shell_tools.sh) extract the last field with `awk`, display recent records and define a log filter. The noninteractive script enables alias expansion locally. Neither runner edits a shell startup file.

## 7. Code explanation

- `sys.stdin` is iterable. The consumer starts with the first row and keeps a counter, the first value and the current value. For `n` bounded-length lines it takes `O(n)` time and `O(1)` working memory. The saved log takes `O(n)` disk space.
- `fullmatch` rejects trailing text. The parser accepts Windows and Unix line endings. Comparing each epoch with the running line number detects both gaps and duplicates.
- `raise SystemExit(main())` forwards the result to the parent process. In Java, a launcher can use `ProcessBuilder` and inspect `waitFor()`. When using pipes, both languages must drain outputs or redirect them to avoid blocking on full buffers.
- In Bash the default pipeline status comes from the final command. With `set -o pipefail` it is the rightmost nonzero status, or zero if all stages succeeded. In PowerShell, save `$LASTEXITCODE` immediately after the native call. For a process created by `Start-Process -PassThru`, wait and read its `ExitCode` property.

## 8. Execution

### PowerShell on Windows

Use PowerShell 7 from the repository root after the [initial setup](../../README.md#quick-start). The core program uses only the standard library.

```powershell
$lab = '.\00-setup-and-tooling\10-terminal-and-shell'
$python = '.\.venv\Scripts\python.exe'
& "$lab\run_lab.ps1"
& $python -B -m unittest discover -s $lab -v
```

Observed output includes the expected rejection of the incomplete run.

```text
Background process observed: python
epoch=98 loss=0.0102
epoch=99 loss=0.0101
epoch=100 loss=0.0100
epochs=100 first=1.0000 last=0.0100
Interrupted: producer=3 rows=3 summary=1
ERROR interrupted before epoch=4
ERROR Expected 100 epochs, received 3.
```

The following commands inspect the generated files and demonstrate why a combined log cannot be fed to the strict parser. The last command returns 1 by design.

```powershell
$work = "$lab\work\powershell"
Get-Content -LiteralPath "$work\metrics.log" -Tail 3
Select-String -LiteralPath "$work\failure.log" -Pattern '^ERROR'
Get-Content -LiteralPath "$work\metrics.log" | & $python -B "$lab\main.py" summarize
& $python -B "$lab\main.py" simulate --epochs 3 > "$work\combined.log" 2>&1
Get-Content -LiteralPath "$work\combined.log" | & $python -B "$lab\main.py" summarize --expected 3
```

### Git Bash on Windows

From the repository root in Git Bash, run the script in a child shell. It uses the Windows project interpreter explicitly.

```bash
bash --noprofile --norc ./00-setup-and-tooling/10-terminal-and-shell/run_bash.sh
```

The script runs the same 100 measurements and compares two interrupted pipelines. Here the three stage codes belong to Python, `grep` and `wc -l` in that order.

```text
Default: rows=3 statuses=3 0 0 pipeline=0
With pipefail: pipeline=3
ERROR interrupted before epoch=4
```

The script exits successfully after verifying the intentional failures. Generated files stay under the ignored `work/powershell/` and `work/bash/` directories.

## 9. Production approach

### Background jobs and persistent sessions

In Bash, `&` returns the prompt, `$!` identifies the most recent background job's process and `wait` retrieves its status. `nohup` changes handling of the hangup signal. For an interactive workspace that can be reattached, tmux separates the session from the client terminal. The server and its host still need to stay alive.

| tmux action | Command or keys |
|---|---|
| Create a named session | `tmux new-session -s training` |
| Split left and right | **Ctrl+B**, then **%** |
| Split above and below | **Ctrl+B**, then **"** |
| Move between panes | **Ctrl+B**, then an arrow key |
| Detach the client | **Ctrl+B**, then **D** without Shift |
| List sessions | `tmux list-sessions` |
| Reattach | `tmux attach-session -t training` |

### Reproducible local terminal session

The optional [container](Dockerfile) uses a pinned Python base and installs the terminal tools in its own image. Its build needs package access. Run from PowerShell with Docker Desktop in Linux container mode.

```powershell
docker build --tag ai-shell-lab:local $lab
docker run --rm --network none --pids-limit 128 --memory 256m ai-shell-lab:local
```

The [session check](linux_lab.sh) runs the producer with `tee`, `htop` and a live `tail -f` in three panes. A temporary terminal client attaches and detaches twice. The script verifies the completion marker, the full report and the last row shown by the viewer. It then runs the [transfer check](transfer.sh) inside the same disposable container. These two shell files are container entry points. Use the Docker command above to run them.

```text
epochs=100 first=1.0000 last=0.0100
htop
epoch=100 loss=0.0100
tmux: 3 panes, two client attachments, final row visible in tail
SSH loopback: scp upload and rsync download matched byte for byte
```

The transfer uses temporary keys, a known host key and an SSH service listening only on the container loopback interface. It creates a results directory over SSH, uploads the log with `scp` and retrieves the directory contents with `rsync`. A byte comparison verifies the transfer. No host folder or port is shared. No personal SSH configuration is used.

## 10. Real-world applications

On an authorized compute host, use SSH to open a shell, tmux to preserve a session and a separate pane for resource monitoring. `htop` shows CPU and memory pressure. On supported GPUs, `nvtop` or `nvidia-smi` can help distinguish GPU utilization from memory use. The GPU monitors were outside this CPU-only run. SSH local forwarding can expose a remote dashboard to a local client when the host permits it.

A Java job runner can collect the exit status and validated report before marking an experiment complete. Keep diagnostics available separately. For work that must resume after a host restart, use application checkpoints and a job scheduler. A terminal session alone cannot restore lost process memory.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/terminal-and-shell) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/10-terminal-and-shell) · [PowerShell pipelines](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_pipelines) · [PowerShell redirection](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_redirection) · [Bash manual](https://www.man7.org/linux/man-pages/man1/bash.1.html) · [tmux guide](https://github.com/tmux/tmux/wiki/Getting-Started) · [SSH](https://man.openbsd.org/ssh) · [rsync](https://download.samba.org/pub/rsync/rsync.1)

[Previous · Data Management](../09-data-management/README.md) · [Next · Linux for AI](../11-linux-for-ai/README.md)
