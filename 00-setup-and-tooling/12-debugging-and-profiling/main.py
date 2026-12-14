"""Diagnose a silent ticket scoring bug with the Python standard library."""

import csv
import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path

LAB = Path(__file__).resolve().parent
DATA = LAB.parent / "09-data-management"
LOGGER = logging.getLogger(__name__)


def check_ids(groups: dict[str, list[str]]) -> None:
    """Fail before scoring if an ID appears twice, even within the same split."""
    seen: dict[str, str] = {}
    for name, ids in groups.items():
        for ticket_id in ids:
            if ticket_id in seen:
                raise ValueError(
                    f"{ticket_id} repeated in {seen[ticket_id]} and {name}"
                )
            seen[ticket_id] = name


def load_batches() -> dict[str, tuple[list[float], list[float]]]:
    """Pair illustrative input scores by ID with the saved labels and split membership."""
    manifest = json.loads(
        (DATA / "outputs/split-manifest.json").read_text(encoding="utf-8")
    )
    groups = manifest["members"]
    check_ids(groups)
    with (DATA / "data/tickets.csv").open(encoding="utf-8-sig", newline="") as source:
        labels = {}
        for row in csv.DictReader(source):
            key = row["ticket_id"]
            if key in labels or row["urgent"] not in ("0", "1"):
                raise ValueError(f"Invalid or duplicate label for {key}")
            labels[key] = float(row["urgent"])

    # These four scores are synthetic inputs, not predictions from a deployed system.
    scores = {"train": {"T14": 0.4, "T5": 0.6}, "validation": {"T9": 0.8, "T20": 0.2}}
    batches = {}
    for name, examples in scores.items():
        if (
            not examples.keys() <= set(groups[name])
            or not examples.keys() <= labels.keys()
        ):
            raise ValueError(f"Missing or misplaced {name} tickets")
        batches[name] = list(examples.values()), [labels[key] for key in examples]
    return batches


def squared_error(score: float, target: float) -> float:
    difference = score - target
    error = difference * difference
    if not math.isfinite(error):
        raise ValueError("Non-finite squared error")
    return error


def paired_mse(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Compare each score with its own target, consuming one pair at a time."""
    if not scores or len(scores) != len(labels):
        raise ValueError("Expected equally sized, nonempty inputs")
    errors = (squared_error(p, y) for p, y in zip(scores, labels, strict=True))
    return math.fsum(errors) / len(scores)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    scores, labels = load_batches()["validation"]
    LOGGER.info("Checked split membership and loaded two validation tickets")
    # Deliberately reproduce all-pairs subtraction on this two-record fixture only.
    wrong = [[squared_error(p, y) for y in labels] for p in scores]
    print("All-pairs errors:", [[round(value, 4) for value in row] for row in wrong])
    print(f"All-pairs MSE: {math.fsum(map(sum, wrong)) / len(scores)**2:.4f}")
    print(f"Paired MSE: {paired_mse(scores, labels):.4f}")


if __name__ == "__main__":
    main()
