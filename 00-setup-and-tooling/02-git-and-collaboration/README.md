# Phase 00 · Lesson 02 | Git & Collaboration

[Roadmap](../../ROADMAP.md#phase-00) · [Previous lesson](../01-dev-environment/README.md) · [Application](main.py) · [Tests](tests/test_lab.py) · [Progress](../../PROGRESS.md)

**Key idea** — One file can have three different versions at the same time. To determine what a teammate will receive, follow the content you staged, the commit that captured it and the branch you shared.

This lesson follows the [course page](https://aiengineeringfromscratch.com/learn/setup-and-tooling/git-and-collaboration) and the [reference lesson at the local revision](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/02-git-and-collaboration/docs/en.md). The course labels this a Learn lesson and supplies Git commands and explanations. We wrote a Python lab that runs real Git commands locally.

## 1 · The Problem | Why did the team get different results?

Imagine a Java backend routing support tickets. A Python service assigns each ticket an urgency score between zero and one. Any score at or above a configured `threshold` sends the ticket to the urgent queue.

Your experiment flags one urgent ticket. A teammate runs the same scores and flags two. You might start by inspecting the model or data versions. In this case the difference was one line in `threshold.txt`. You ran the latest edit on disk, while your teammate received the earlier version.

## 2 · The Concept | Where each version lives

| Location | What it holds | How to inspect it in the lab |
|---|---|---|
| Working tree | The file on disk that the application reads | `Get-Content threshold.txt` |
| Staging area or index | The content prepared for the next ordinary commit | `git show :threshold.txt` |
| Local repository | The local history of commits. `HEAD` leads to the current commit | `git show HEAD:threshold.txt` |
| Remote | Another repository used to exchange history. Our connection is named `origin` | `git remote -v` |

In IntelliJ, selecting some edits for a commit while leaving others for later separates one logical change from the rest. Git lets you see that boundary even within a single file.

**Git** manages versions. **GitHub** hosts repositories and provides collaboration tools. A **fork** creates a related repository under an account on a hosting service. A **clone** creates a local copy and usually configures a remote named `origin`. We created `origin.git` as a local **bare repository**, which holds history and branches without an editable working tree. We did not create an online fork or publish any work.

## 3 · Under the Hood | What happens at git add

The following sequence took place in the author's working copy.

1. We started on `main` with `0.50`. We created `my-progress` using `git switch -c my-progress`, equivalent here to the course's `git checkout -b my-progress`.
2. We wrote `0.70` and ran `git add threshold.txt`. Git staged the file content as it existed at that moment.
3. We changed the file on disk to `0.90` and saved it without running `git add` again.
4. Git reported `MM threshold.txt`. The first `M` means the index differs from `HEAD`. The second means the working file differs from the index.
5. We ran `git commit -m "Raise the review threshold to 0.70"`. This ordinary commit recorded `0.70` from the index. The status then showed ` M threshold.txt`. The leading space indicates no staged change. The remaining `M` identifies the unstaged edit to `0.90`.

The [git add documentation](https://git-scm.com/docs/git-add) explains how the index captures content at staging time. Our commit command used neither `-a` nor a file path.

### Inside a commit

We inspected commit `7e7df50` in the completed run using `git cat-file` and `git ls-tree`.

| Object or reference | Purpose | Observed result |
|---|---|---|
| Blob | Stores file content | `ac37bbe` contains `0.70` |
| Tree | Maps names to objects and represents a directory | `b0abfc3` contains `threshold.txt` and `.gitignore` |
| Commit | Points to a tree and records parents, identity, message and time | `7e7df50` has parent `511336a` |
| Branch | A movable name pointing to a commit | `my-progress` points to `7e7df50` |

The blob for `.gitignore` remained `dd5e924` across the change. Git reused the unchanged content. Creating a branch only requires a new reference to a commit. In our session `HEAD` pointed to the current branch name. See [Git's guide to branches and objects](https://git-scm.com/book/en/v2/Git-Branching-Branches-in-a-Nutshell).

## 4 · Mathematics | The effect of changing one number

We used five fixed synthetic scores to make each version's effect measurable.

```text
0.20   0.55   0.68   0.70   0.93
```

Let `s` be the ticket score and `t` the threshold. The condition `s >= t` includes scores equal to the threshold. Count how many scores satisfy it.

| Version before the commit | Matching scores | Urgent tickets |
|---|---|---:|
| `HEAD = 0.50` | 0.55, 0.68, 0.70, 0.93 | 4 of 5 |
| `Index = 0.70` | 0.70, 0.93 | 2 of 5 |
| `Working Tree = 0.90` | 0.93 | 1 of 5 |

The ticket scoring exactly `0.70` qualifies in the second row because we used `>=`. We have no ground-truth labels, so the counts alone cannot establish which threshold is best.

## 5 · Visualization | History of the two experiments

The arrows show how the work progressed from older to newer commits. Internally, a commit stores references to its parents.

```mermaid
flowchart LR
    A["511336a · main at start<br/>0.50"] --> B["7e7df50 · my-progress<br/>0.70"]
    A --> M["581ba18 · merged main<br/>0.70"]
    B --> M
    B --> C["3706f2d · experiment/strict<br/>0.90 · author only"]
```

After sharing `my-progress`, we saved the `0.90` edit on the local `experiment/strict` branch. The reviewer merged only `my-progress`. We chose `--no-ff` to make the merge visible as a commit with two parents even though a fast-forward was possible.

## 6 · Build From Scratch | Local repositories for a two-person team

The [application](main.py) creates a fresh directory under `runs/` for each run. It requires Git and the Python standard library.

| Directory | Role |
|---|---|
| `author/` | The developer's working copy, including both experimental branches |
| `origin.git/` | The shared local repository holding `main` and `my-progress` |
| `reviewer/` | The reviewer's working copy created with `git clone` |

We set sample identities in each working copy with `git config --local`. The name and email identify the commit author. Remote write permissions are managed separately. We left global settings untouched and kept initialization inside the lab.

### Collaboration sequence

| Participant | Command | Result |
|---|---|---|
| Author | `git push -u origin my-progress` | Shared the branch through the `0.70` commit and configured upstream tracking |
| Reviewer | `git fetch origin` | Fetched updates. `origin/my-progress` held `0.70` while the reviewer's `main` stayed at `0.50` |
| Reviewer | `git merge --no-ff origin/my-progress -m "Merge reviewed threshold"` | Recorded a merge on `main` after checking the proposed value |
| Reviewer | `git push origin main` | Updated `main` in the shared local repository |
| Author | `git pull --ff-only origin main` | Fetched and fast-forwarded the author's branch to `581ba18` |

The remote-tracking reference `origin/my-progress` represents the last known state of that branch. In this example `fetch` leaves the working files untouched. A `pull` fetches and then attempts to integrate the update into the current branch. The `--ff-only` option refuses an update when the histories have diverged and require additional integration. See the [pull](https://git-scm.com/docs/git-pull) and [merge](https://git-scm.com/docs/git-merge) documentation.

## 7 · Code Explanation | How the lab runs

```python
def urgent_count(threshold: float) -> int:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    return sum(score >= threshold for score in SCORES)
```

- The chained comparison checks that the threshold lies in the allowed interval. In Java this would usually involve two comparisons joined by `&&`.
- The generator inside `sum` produces one Boolean per ticket. In this sum, `True` contributes one and `False` contributes zero. The Java equivalent is close to `scores.stream().filter(s -> s >= threshold).count()`.
- Counting `n` tickets takes `O(n)` time and `O(1)` extra space. Git operations have separate costs that depend on the files and objects involved.

The helper `git(folder, *args)` resembles Java's `ProcessBuilder`. It passes each argument separately. The `cwd` parameter selects the repository for that process. With `check=True` a failed command stops the run, while `timeout=30` sets a 30-second limit. We limited the lab's Git transport to the `file` protocol.

The function `read_threshold` builds a reference such as `HEAD:threshold.txt`. Passing an empty revision produces `:threshold.txt`, which reads the index. A normal file read using `Path.read_text` retrieves the version on disk.

## 8 · Execution | Local run on 13 December 2026

We ran the following PowerShell commands from the learning project root.

```powershell
$lesson = '.\00-setup-and-tooling\02-git-and-collaboration'
& .\.venv\Scripts\python.exe "$lesson\main.py"
& .\.venv\Scripts\python.exe -m unittest discover -s $lesson -v
```

The full run exited with code 0. These lines capture the key observations.

```text
MM threshold.txt
HEAD         0.50 -> 4/5 urgent
Index        0.70 -> 2/5 urgent
Working tree 0.90 -> 1/5 urgent
Committed 0.70
After commit:  M threshold.txt
After fetch: main=0.50, origin/my-progress=0.70
After pull: main=0.70
```

All ten tests passed with exit code 0. They cover equality at the threshold, invalid values, rejection of an unexpected proposal, history comparisons and ignored files. The first local transfer exited with code 128 because the restricted session prevented Git for Windows from starting a subprocess. The retry succeeded with permission for local execution. No connection to GitHub was needed.

### Two saved experiments

- [Before the commit](runs/team-9y8z928p/author/) preserves the first attempt's working copy at the intentional `MM` state. The uncommitted edit is part of the lesson.
- [After the merge](runs/team-ru7nb99c/author/) contains the author's completed run alongside the [reviewer's copy](runs/team-ru7nb99c/reviewer/) and the shared repository. New runs may generate different directory names and commit IDs.

We used these read-only commands from the learning project root to inspect both working copies.

```powershell
$paused = '.\00-setup-and-tooling\02-git-and-collaboration\runs\team-9y8z928p\author'
$authorPath = '.\00-setup-and-tooling\02-git-and-collaboration\runs\team-ru7nb99c\author'
git -C $paused status --short
git -C $paused diff --cached -- threshold.txt
git -C $paused diff -- threshold.txt
git -C $authorPath log --oneline --graph --all --decorate
git -C $authorPath show main:threshold.txt
git -C $authorPath show experiment/strict:threshold.txt
git -C $authorPath check-ignore -v demo.pt demo.pth demo.safetensors demo.ckpt
```

The output of `git diff --cached` showed the change from `0.50` to `0.70`. The output of `git diff` showed the change from `0.70` to `0.90`. In the completed run both branch values matched the diagram.

We also inspected the course repository's history with read-only commands.

```powershell
$ref = 'C:\Learning\ai-engineering-from-scratch'
git --no-optional-locks -C $ref --no-pager log --oneline -6 -- phases/00-setup-and-tooling
git --no-optional-locks -C $ref --no-pager show --stat --format="%h %s" 2b62eda33 -- phases/00-setup-and-tooling/02-git-and-collaboration
```

Commit `2b62eda33` introduced the lesson in 99 lines. Commit `e6014b07f` added eight lines of hints to the same file. We used `log` to locate changes and `show` to inspect a specific change.

## 9 · Production Approach | What belongs in the repository?

We extended the [learning project's root ignore file](../../.gitignore) while retaining its existing rules. We checked four empty sample files in the lab. They appeared with `!!` under `git status --ignored` and stayed out of the reviewer's copy.

```gitignore
*.pt
*.pth
*.safetensors
*.ckpt
```

Checkpoints capture training state and can be large. Keep code, configuration, evaluation tests and the model version identifier in Git. Store weights in a versioned artifact store. Ignore rules apply to untracked files. Adding a pattern leaves already tracked files and their history intact. See the [gitignore documentation](https://git-scm.com/docs/gitignore).

In a production team, the reviewer inspects code changes and evaluation results on known data through a pull request. CI tests the exact commit. Our condition `proposal == 0.70` checks that the proposed version matches the agreement. Model quality requires a separate evaluation.

## 10 · Real World Applications | Explaining a change in behavior

If the support team sees a shift in urgent-ticket volume after deployment, check the Java service version, Python code revision, model version, effective runtime threshold and evaluation dataset version. The same commit can run with different external settings. Record the configuration actually used for each experiment.

**Checkpoint** — Lesson 02 is complete. Continue with [03 · GPU Setup & Cloud](../03-gpu-setup-and-cloud/).
