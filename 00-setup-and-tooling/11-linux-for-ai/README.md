# 11 · Linux for AI

[Phase 00](../../ROADMAP.md#phase-00) · [Python CLI](main.py) · [Linux checks](check_linux.sh) · [PowerShell launcher](run_linux.ps1) · [Tests](tests/test_main.py)

## 1. The problem

A reporting worker lists `tickets.csv` in the input directory. Opening the file returns `Permission denied`. The file already grants read access. Which permission is missing?

The lab changes one bit on a temporary directory, runs the same program again and checks the opposite case. It uses the [synthetic tickets from Lesson 09](../09-data-management/data/tickets.csv) and the exit-status checks from [Lesson 10](../10-terminal-and-shell/README.md). All permission experiments run as an unprivileged Linux account.

## 2. The concept

Linux organizes paths under a single root, `/`. A relative path such as `inbox/tickets.csv` starts at the process's current working directory. The shell expands `~` to a home directory. A program receiving a literal tilde may need to expand it explicitly.

| Location | What an AI job might use it for |
|---|---|
| `/home` | A user's project files and caches |
| `/tmp` | Short-lived scratch files. The lab uses a private temporary filesystem. |
| `/usr` and `/usr/local` | Installed utilities and libraries |
| `/etc` | System and service configuration |
| `/var/log` | Logs on systems that write them to files |
| `/mnt` | A possible mount point for datasets or model storage |
| `/proc` and `/sys` | Kernel views of processes, devices and system state |

A process has a user ID (UID) and group IDs (GIDs). Files and directories have owners, groups and permission bits. For ordinary access without extra access-control rules, Linux selects the owner bits if the process owns the entry, otherwise the matching group bits, otherwise the other bits. The three classes are alternatives.

| Bit | Regular file | Directory |
|---|---|---|
| `r` | Read contents | List entry names |
| `w` | Modify contents | Change entries, normally together with search permission |
| `x` | Execute an eligible file directly | Search or traverse the directory to resolve a name |

## 3. Under the hood

The [image build](Dockerfile) sets the source CSV to `640` with owner `root` and group `lab`. The runtime account `worker` belongs to `lab`. It reads the source through the group bit. A separate copy in a temporary `inbox` is owned by the worker. The script keeps the copy at `640` throughout the following checks.

| Directory mode | Owner bits | List names | Read the known path |
|---|---|---|---|
| `400` | `r--` | Yes | No |
| `500` | `r-x` | Yes | Yes |
| `100` | `--x` | No | Yes |

The kernel must resolve every directory component before it can check the file itself. At `400`, `ls -1 inbox` can read the list of names. A detailed listing may also request metadata and fail. Adding `u+x` permits lookup. Removing `u-r` later prevents listing, while a reader that knows the exact name can still open the readable file.

A second failure uses `Tickets.csv` instead of `tickets.csv`. Once traversal works, the incorrect name produces a missing-file error on this case-sensitive filesystem. The report command returns 3 for permission denial and 4 for a missing path. Malformed data returns 1. These codes belong to this CLI.

## 4. Mathematics

Each octal digit represents three binary bits. For one access class let `r`, `w` and `x` each be 0 or 1. Its digit is `4r + 2w + x`.

| Digit | Binary | Calculation | Access |
|---|---|---|---|
| 6 | 110 | 4 + 2 | `rw-` |
| 5 | 101 | 4 + 1 | `r-x` |
| 4 | 100 | 4 | `r--` |
| 0 | 000 | 0 | `---` |

For `640` the owner receives 6, the group receives 4 and others receive 0. For the directory, changing `400` to `500` adds only the owner's search bit. The three digits have `8 × 8 × 8 = 512` possible combinations.

A creation mask removes bits from the requested mode. With `umask 027`, a new ordinary file requested as `0666` gets `0666 & ~0027 = 0640` in this environment. The script checks this on the report. The mask applies at creation time.

## 5. Visualization

```mermaid
flowchart TD
    A["Open inbox/tickets.csv"] --> B{"Can the process traverse inbox?"}
    B -->|No| C["Permission denied at mode 400"]
    B -->|Yes| D{"Does the exact filename exist?"}
    D -->|No| E["File not found for Tickets.csv"]
    D -->|Yes| F{"Can the process read the file?"}
    F -->|No| G["Permission denied on the file"]
    F -->|Yes| H["20 tickets, 9 urgent, 11 routine"]
```

## 6. Build from scratch

The [program](main.py) has two independent commands. `mode` decodes the nine basic access bits without changing anything. `report` opens the CSV, validates each row and writes one JSON document after the entire input has passed validation.

```python
symbols = ((4, "r"), (2, "w"), (1, "x"))
groups = []
for digit in mode:
    bits = int(digit, 8)
    groups.append("".join(letter if bits & mask else "-" for mask, letter in symbols))
```

The [Linux script](check_linux.sh) uses a scratch directory on a temporary filesystem. It publishes the report with `mv` only after the producer returns success. The final filename therefore stays absent if validation fails before the rename.

## 7. Code explanation

- `int(digit, 8)` interprets an octal digit. Bitwise AND tests one permission. With `6 & 4` the result is 4, so the decoder prints `r`. With `6 & 1` it gets 0 and prints `-`. Java uses the same operator and requires an explicit check such as `(bits & mask) != 0`.
- `Path(__file__).resolve()` anchors the default dataset path to the project. A supplied relative filename is resolved from the working directory, like a relative Java NIO path. The tests launch the program from another directory.
- Python maps file access failures to exceptions such as `PermissionError` and `FileNotFoundError`. The corresponding Java NIO exceptions include `AccessDeniedException` and `NoSuchFileException`. The actual open operation determines whether access succeeds.
- The decoder uses constant time and space. Counting `n` bounded-size rows costs `O(n)` time and constant extra space. The program reuses the earlier dataset and assumes its IDs have already been checked for uniqueness.
- The decoder covers ordinary modes. ACLs, mount flags, capabilities and other system policies can also affect effective access. The script verifies real reads independently of the decoder.

## 8. Execution

### Portable Python checks

Run from the repository root in PowerShell after the [initial setup](../../README.md#quick-start). No new host packages are needed.

```powershell
$lab = '.\00-setup-and-tooling\11-linux-for-ai'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py" mode 640
& $python -B "$lab\main.py" mode 750
& $python -B "$lab\main.py" report
& $python -B -m unittest discover -s $lab -v
```

```text
640 -> rw- r-- ---
750 -> rwx r-x ---
{"tickets": 20, "urgent": 9, "routine": 11}
```

### Real Linux checks

Use Docker Desktop in Linux container mode with BuildKit. The initial build needs package access. The [launcher](run_linux.ps1) passes the lesson directory and the small ticket data directory as separate build contexts. The containers run with a read-only root filesystem, a 16 MiB temporary filesystem, no external network, no published ports and no host mounts.

```powershell
& "$lab\run_linux.ps1"
```

Selected output from the successful run includes two deliberate failures.

```text
Account: worker | UID=10001 GID=10001
Input: 640 root:lab
Directory 400 lists: tickets.csv
Permission denied. Check file access and parent directory traversal.
Directory 500 | file 640
File not found. Check the path and its letter case.
inbox/tickets.csv
ticket_id,summary,urgent
T20,Enable a compact table view,0
{"tickets": 20, "urgent": 9, "routine": 11}
Directory 100 | listing denied | known file readable
HTTP loopback: exact match | server stopped with SIGTERM
```

The second container runs the same 15 Python tests as Windows. One test compares all 512 basic modes with `stat.filemode`. A portable test simulates permission denial to check the exit code. The first container demonstrates the actual kernel behavior.

## 9. Production approach

### Inspect before changing permissions

| Task | Useful Linux commands |
|---|---|
| Identify the account and location | `whoami`, `id`, `pwd`, `cd ..` |
| Inspect directories and file modes | `ls -la`, `ls -ld inbox`, `stat -c '%a %U:%G' inbox` |
| Create and organize working files | `mkdir -p`, `touch`, `cp`, `mv` |
| Read and search | `head`, `tail`, `less`, `grep`, `find` |
| Check the filesystem containing the job directory | `df -h .` |
| Measure space used by selected directories | `du -sh inbox results` |
| Identify the running process | `ps`, `htop`, `/proc` |

`chmod` changes access bits. `chown` changes ownership or group assignment. The image build assigns ownership once, then switches to the ordinary worker. Broad write access or running every job with `sudo` would hide the original error and increase the impact of mistakes.

### Packages, processes and services

On Debian and Ubuntu, `apt update` refreshes package indexes and `apt install` installs system packages. The Dockerfile uses `apt-get` for scripted installation of `curl` and `procps`. Python libraries belong in the project's virtual environment. The build uses a fixed base image digest, while package versions come from the distribution repositories.

The script starts a short-lived HTTP server on the container's loopback interface. It records the child PID, waits for the listening message, checks the process with `ps` and `/proc`, downloads the report with `curl` and compares bytes. It sends `SIGTERM` only to that child and waits for it. Bash reports 143 for this signal termination in the lab.

On a host running systemd, `systemctl status` inspects a service, `start` starts it now and `enable` configures startup according to its unit. A tmux session from [Lesson 10](../10-terminal-and-shell/README.md) supports interactive work. A managed inference service also needs restart and readiness policies. The temporary HTTP server is for local verification.

### Windows, WSL and macOS

- Windows paths commonly use drive letters. WSL can expose Windows drives under `/mnt`. Permission behavior on mounted Windows files depends on metadata and Windows access rules. The lab uses a Linux-native temporary filesystem.
- Match filename case exactly. The [Git attributes](.gitattributes) keep shell scripts on LF line endings so the interpreter line remains valid on Linux.
- macOS often uses Homebrew and zsh. Debian-based hosts commonly use APT and Bash. Utility options can differ between BSD and GNU tools. Check the remote host before relying on local flags or a desktop clipboard.

## 10. Real-world applications

A Java backend can enqueue a report job under a dedicated Linux account. Grant access to the dataset through a group, make the input read-only and provide a separate writable output directory. A missing artifact should trigger a path check. A permission error should trigger inspection of the service identity and each directory in the path.

On a GPU host, check the intended data mount and available disk space before downloading weights. Verify the driver and GPU independently. The local run used CPU containers. It did not provision a cloud host, change WSL settings or start a systemd service.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/linux-for-ai) · [Reference lesson](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/11-linux-for-ai) · [Linux path resolution](https://man7.org/linux/man-pages/man7/path_resolution.7.html) · [chmod](https://www.man7.org/linux/man-pages/man1/chmod.1.html) · [APT](https://documentation.ubuntu.com/server/how-to/software/package-management/) · [WSL file permissions](https://learn.microsoft.com/en-us/windows/wsl/file-permissions) · [systemctl](https://man7.org/linux/man-pages/man1/systemctl.1.html)

[Previous · Terminal & Shell](../10-terminal-and-shell/README.md) · [Next · Debugging & Profiling](../12-debugging-and-profiling/README.md)
