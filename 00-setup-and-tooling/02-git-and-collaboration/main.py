"""Run a local Git collaboration lab with synthetic support ticket scores.

Each run creates new repositories under this lesson's runs/ directory.
Requires Git and the Python standard library. No GitHub account is involved.
"""

import os
import subprocess
import tempfile
from pathlib import Path

LESSON = Path(__file__).resolve().parent
RUNS = LESSON / "runs"
SETTING = "threshold.txt"
SCORES = (0.20, 0.55, 0.68, 0.70, 0.93)


def git(folder: Path, *args: str) -> str:
    """Run Git in the specified directory. Only local file transfers are allowed."""
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(key, None)
    env["GIT_ALLOW_PROTOCOL"] = "file"
    result = subprocess.run(
        ["git", *args], cwd=folder, env=env, text=True, encoding="utf-8",
        capture_output=True, check=True, timeout=30,
    )
    return result.stdout.rstrip()


def configure_identity(repo: Path, role: str) -> None:
    git(repo, "config", "--local", "user.name", f"Lab {role}")
    git(repo, "config", "--local", "user.email", f"{role}@example.invalid")


def set_threshold(repo: Path, threshold: float) -> None:
    (repo / SETTING).write_text(f"{threshold:.2f}\n", encoding="utf-8")


def read_threshold(repo: Path, revision: str) -> float:
    """HEAD reads the last commit. An empty revision reads the index."""
    return float(git(repo, "show", f"{revision}:{SETTING}"))


def urgent_count(threshold: float) -> int:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    return sum(score >= threshold for score in SCORES)


def create_team(lab: Path) -> tuple[Path, Path]:
    """Start a local shared repository and two independent working copies."""
    origin, author, reviewer = lab / "origin.git", lab / "author", lab / "reviewer"
    git(lab, "init", "--bare", "-b", "main", "origin.git")
    git(lab, "init", "-b", "main", "author")
    configure_identity(author, "author")
    git(author, "remote", "add", "origin", origin.as_posix())

    set_threshold(author, 0.50)
    (author / ".gitignore").write_text("*.pt\n*.pth\n*.safetensors\n*.ckpt\n", encoding="utf-8")
    git(author, "add", ".gitignore", SETTING)
    git(author, "commit", "-m", "Start ticket routing at 0.50")
    git(author, "push", "-u", "origin", "main")
    git(lab, "clone", "--no-local", origin.as_posix(), "reviewer")
    configure_identity(reviewer, "reviewer")
    return author, reviewer


def stage_experiment(author: Path) -> None:
    git(author, "switch", "-c", "my-progress")
    set_threshold(author, 0.70)
    git(author, "add", SETTING)
    set_threshold(author, 0.90)  # A second edit after git add.
    print(git(author, "status", "--short"))
    versions = {
        "HEAD": read_threshold(author, "HEAD"),
        "Index": read_threshold(author, ""),
        "Working tree": float((author / SETTING).read_text(encoding="utf-8")),
    }
    for name, value in versions.items():
        print(f"{name:12} {value:.2f} -> {urgent_count(value)}/{len(SCORES)} urgent")

    git(author, "commit", "-m", "Raise the review threshold to 0.70")
    git(author, "push", "-u", "origin", "my-progress")
    print(f"Committed {read_threshold(author, 'HEAD'):.2f}")
    print("After commit:", git(author, "status", "--short"))

    # Keep the unstaged edit on a separate local branch without publishing it.
    git(author, "switch", "-c", "experiment/strict")
    git(author, "add", SETTING)
    git(author, "commit", "-m", "Keep the stricter 0.90 trial local")
    git(author, "switch", "main")


def review_change(reviewer: Path) -> None:
    git(reviewer, "fetch", "origin")
    current = read_threshold(reviewer, "main")
    proposal = read_threshold(reviewer, "origin/my-progress")
    print(f"After fetch: main={current:.2f}, origin/my-progress={proposal:.2f}")
    if proposal != 0.70:
        raise ValueError("Unexpected threshold. Stop before merging.")
    git(reviewer, "merge", "--no-ff", "origin/my-progress", "-m", "Merge reviewed threshold")
    git(reviewer, "push", "origin", "main")


def run_lab() -> Path:
    RUNS.mkdir(exist_ok=True)
    lab = Path(tempfile.mkdtemp(prefix="team-", dir=RUNS))
    print(f"Lab: {lab}")
    author, reviewer = create_team(lab)
    for suffix in ("pt", "pth", "safetensors", "ckpt"):
        (author / f"demo.{suffix}").touch()
    print("Ignored:", git(author, "status", "--short", "--ignored").splitlines())
    stage_experiment(author)
    review_change(reviewer)
    git(author, "pull", "--ff-only", "origin", "main")
    print(f"After pull: main={read_threshold(author, 'main'):.2f}")
    print(git(author, "log", "--graph", "--oneline", "--all", "--decorate"))
    return lab


if __name__ == "__main__":
    try:
        run_lab()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Git failed ({error.returncode}): {error.stderr.strip()}") from error
