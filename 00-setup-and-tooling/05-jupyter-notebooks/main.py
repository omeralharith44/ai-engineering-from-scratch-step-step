"""Count synthetic support tickets using only the Python standard library."""

import csv
from collections.abc import Iterable
from pathlib import Path

DATA = Path(__file__).with_name("tickets.csv")
THRESHOLDS = (0.50, 0.70, 0.90)


def load_scores(path: Path = DATA) -> tuple[float, ...]:
    """Read the same score column in a script or an interactive kernel."""
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "score" not in reader.fieldnames:
            raise ValueError("A score column is required.")
        return tuple(float(row["score"] or "") for row in reader)


def count_urgent(scores: Iterable[float], threshold: float) -> int:
    """Count scores at or above a threshold in one pass."""
    if isinstance(threshold, bool) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    urgent = 0
    for score in scores:
        if isinstance(score, bool) or not 0 <= score <= 1:
            raise ValueError("Every score must be between 0 and 1.")
        if score >= threshold:
            urgent += 1
    return urgent


def queue_report(scores: Iterable[float], threshold: float) -> str:
    """Compute and label the count together so that both use the same threshold."""
    urgent = count_urgent(scores, threshold)
    label = f"{threshold:.2f}"
    if float(label) != threshold:
        label = str(threshold)
    return f"Threshold {label} | {urgent} urgent"


def main() -> None:
    scores = load_scores()
    for threshold in THRESHOLDS:
        print(queue_report(scores, threshold))


if __name__ == "__main__":
    main()
