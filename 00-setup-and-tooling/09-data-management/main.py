"""Split synthetic tickets reproducibly with only the standard library."""

import argparse
import csv
import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

LAB = Path(__file__).resolve().parent
SOURCE = LAB / "data" / "tickets.csv"
BASELINE = LAB / "outputs" / "split-manifest.json"
WORK = LAB / "work"


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    summary: str
    urgent: int


def read_tickets(path: Path) -> Iterator[Ticket]:
    """Validate a single row at a time, including CSV quoting."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["ticket_id", "summary", "urgent"]:
            raise ValueError("Expected columns ticket_id, summary, urgent.")
        for row in reader:
            ticket_id = row["ticket_id"].strip()
            summary = (row["summary"] or "").strip()
            if (
                None in row
                or not ticket_id
                or not summary
                or row["urgent"] not in ("0", "1")
            ):
                raise ValueError(f"Invalid ticket at line {reader.line_num}.")
            yield Ticket(ticket_id, summary, int(row["urgent"]))


def json_line(ticket: Ticket) -> str:
    return json.dumps(asdict(ticket), ensure_ascii=False, separators=(",", ":")) + "\n"


def fingerprint(tickets: list[Ticket]) -> str:
    """Hash all normalized records in ID order, independent of CSV row order."""
    digest = hashlib.sha256()
    for ticket in sorted(tickets, key=lambda row: row.ticket_id):
        digest.update(json_line(ticket).encode("utf-8"))
    return digest.hexdigest()


def split_tickets(
    tickets: list[Ticket],
    seed: int = 42,
    train_pct: int = 80,
    validation_pct: int = 10,
    *,
    stratify: bool = True,
) -> dict[str, list[Ticket]]:
    if min(train_pct, validation_pct) <= 0 or train_pct + validation_pct >= 100:
        raise ValueError("All three percentages must be positive and sum to 100.")
    if len({row.ticket_id for row in tickets}) != len(tickets):
        raise ValueError("Duplicate ticket ID. Resolve duplicates before splitting.")

    size = len(tickets)
    train_count = size * train_pct // 100
    validation_count = size * validation_pct // 100
    boundary = train_count + validation_count
    if not train_count or not validation_count or boundary >= size:
        raise ValueError(
            "Too few tickets for three nonempty splits at these percentages."
        )

    def rank(row: Ticket) -> tuple[bytes, str]:
        key = f"{seed}:{row.ticket_id}".encode("utf-8")
        return hashlib.sha256(key).digest(), row.ticket_id

    ordered = sorted(tickets, key=rank)
    if stratify:
        urgent = [row for row in ordered if row.urgent]
        routine = [row for row in ordered if not row.urgent]

        def take_range(start: int, stop: int) -> list[Ticket]:
            # Round cumulative urgent counts to avoid rounding three totals separately.
            left = (start * len(urgent) + size // 2) // size
            right = (stop * len(urgent) + size // 2) // size
            selected = urgent[left:right] + routine[start - left : stop - right]
            return sorted(selected, key=rank)

        return {
            "train": take_range(0, train_count),
            "validation": take_range(train_count, boundary),
            "test": take_range(boundary, size),
        }

    return {
        "train": ordered[:train_count],
        "validation": ordered[train_count:boundary],
        "test": ordered[boundary:],
    }


def manifest(
    tickets: list[Ticket], groups: dict[str, list[Ticket]], seed: int, stratify: bool
) -> dict:
    members = {
        name: [ticket.ticket_id for ticket in rows] for name, rows in groups.items()
    }
    assigned = [key for keys in members.values() for key in keys]
    if len(set(assigned)) != len(assigned):
        raise ValueError("Repeated ticket ID across split assignments.")
    if set(assigned) != {row.ticket_id for row in tickets}:
        raise ValueError("Split IDs do not match the source.")
    return {
        "dataset_sha256": fingerprint(tickets),
        "algorithm": "sha256(seed:ticket_id), ascending",
        "stratified": stratify,
        "seed": seed,
        "members": members,
    }


def export(groups: dict[str, list[Ticket]], record: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in groups.items():
        with (directory / f"{name}.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as out:
            out.writelines(json_line(ticket) for ticket in rows)
    (directory / "split-manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--validation", type=int, default=10)
    parser.add_argument(
        "--plain", action="store_true", help="Ignore labels when splitting."
    )
    parser.add_argument(
        "--verify", action="store_true", help="Compare with the saved baseline."
    )
    args = parser.parse_args()

    try:
        preview = [row.ticket_id for row in islice(read_tickets(SOURCE), 3)]
        tickets = list(read_tickets(SOURCE))
        groups = split_tickets(
            tickets, args.seed, args.train, args.validation, stratify=not args.plain
        )
        record = manifest(tickets, groups, args.seed, not args.plain)
        if args.verify and record != json.loads(BASELINE.read_text(encoding="utf-8")):
            parser.error("Dataset or split differs from the saved baseline.")
        export(groups, record, WORK / "splits")
    except ValueError as error:
        parser.error(str(error))

    print(f"Stream preview: {', '.join(preview)}")
    print(f"Rows: {len(tickets)} | Seed: {args.seed} | Stratified: {not args.plain}")
    for name, rows in groups.items():
        urgent = sum(row.urgent for row in rows)
        print(
            f"{name}: {len(rows)} ({len(rows) / len(tickets):.1%}) | urgent: {urgent}"
        )
    print("ID overlap: 0 | Coverage: 100%")
    print(f"Dataset SHA-256: {record['dataset_sha256']}")
    if args.verify:
        print("Baseline: matched")


if __name__ == "__main__":
    main()
