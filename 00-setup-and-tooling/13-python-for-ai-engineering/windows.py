"""Read synthetic service observations and prepare repeatable passes over them."""

import csv
import json
import math
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import islice
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
DATA = Path(__file__).resolve().parent / "data" / "windows.csv"


@dataclass(frozen=True, slots=True)
class Window:
    window_id: str
    retries: int
    latency_ms: float
    review: int

    @property
    def features(self) -> tuple[float, float]:
        return float(self.retries), self.latency_ms


COLUMNS = tuple(field.name for field in fields(Window))


def parse(row: dict) -> Window:
    if not isinstance(row, dict) or set(row) != set(COLUMNS):
        raise ValueError("Expected exactly the four window fields")
    key = row["window_id"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Missing window ID")
    count, latency, label = row["retries"], row["latency_ms"], row["review"]
    if (
        str(label) not in ("0", "1")
        or not str(count).isascii()
        or not str(count).isdigit()
    ):
        raise ValueError("Expected a binary label and nonnegative integer retries")
    try:
        ms = float(latency)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid latency") from error
    if isinstance(latency, bool) or not math.isfinite(ms) or ms < 0:
        raise ValueError("Expected finite, nonnegative latency")
    return Window(key.strip(), int(count), ms, int(label))


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return row


def load(path: Path) -> list[Window]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix == ".csv":
            reader = csv.DictReader(source, strict=True)
            if sorted(reader.fieldnames or []) != sorted(COLUMNS):
                raise ValueError("Invalid CSV header")
            rows = [parse(row) for row in reader]
        elif path.suffix == ".json":
            payload = json.load(source, object_pairs_hook=unique_fields)
            if not isinstance(payload, list):
                raise ValueError("Expected a JSON array")
            rows = [parse(row) for row in payload]
        else:
            raise ValueError("Expected a CSV or JSON file")
    if not rows or len({row.window_id for row in rows}) != len(rows):
        raise ValueError("Expected nonempty data with unique IDs")
    return rows


def save(rows: Sequence[Window], path: Path) -> None:
    """Write a new fixture without overwriting an existing file."""
    if not rows or path.suffix not in (".csv", ".json"):
        raise ValueError("Expected data and a CSV or JSON destination")
    with path.open("x", encoding="utf-8", newline="") as target:
        if path.suffix == ".csv":
            writer = csv.DictWriter(target, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        else:
            json.dump([asdict(row) for row in rows], target, allow_nan=False)


def split(
    rows: Sequence[Window], *, seed: int, fraction: float = 0.2
) -> tuple[list[Window], list[Window]]:
    if len(rows) < 2 or not 0 < fraction < 1:
        raise ValueError("Need two or more rows and a fraction between zero and one")
    if len({row.window_id for row in rows}) != len(rows):
        raise ValueError("Duplicate window ID")
    ordered = sorted(rows, key=lambda row: row.window_id)
    random.Random(seed).shuffle(ordered)
    count = max(1, min(len(rows) - 1, round(len(rows) * fraction)))
    return ordered[count:], ordered[:count]


def batches(
    source: Iterable[T], size: int, *, drop_last: bool = False
) -> Iterator[tuple[T, ...]]:
    """Validate now and consume at most one batch per request."""
    if type(size) is not int or size < 1:
        raise ValueError("Batch size must be a positive integer")

    def generate() -> Iterator[tuple[T, ...]]:
        cursor = iter(source)
        while batch := tuple(islice(cursor, size)):
            if len(batch) == size or not drop_last:
                yield batch

    return generate()
