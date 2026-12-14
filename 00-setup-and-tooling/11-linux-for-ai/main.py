"""Decode Linux access bits and summarize the synthetic support tickets."""

import argparse
import csv
import json
import sys
from pathlib import Path

SOURCE = (
    Path(__file__).resolve().parents[1] / "09-data-management" / "data" / "tickets.csv"
)


def decode_mode(mode: str) -> str:
    """Convert three octal digits to owner, group and other permission triplets."""
    if len(mode) != 3 or any(digit not in "01234567" for digit in mode):
        raise ValueError("Use three octal digits from 0 to 7.")
    symbols = ((4, "r"), (2, "w"), (1, "x"))
    groups = []
    for digit in mode:
        bits = int(digit, 8)
        groups.append(
            "".join(letter if bits & mask else "-" for mask, letter in symbols)
        )
    return " ".join(groups)


def summarize_tickets(path: Path) -> dict[str, int]:
    """Count labels in one pass over the CSV from the data management lab."""
    count = urgent = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != ["ticket_id", "summary", "urgent"]:
            raise ValueError("Expected columns ticket_id, summary, urgent.")
        for row in reader:
            if (
                None in row
                or not row["ticket_id"].strip()
                or not (row["summary"] or "").strip()
                or row["urgent"] not in ("0", "1")
            ):
                raise ValueError(f"Invalid ticket at line {reader.line_num}.")
            count += 1
            urgent += int(row["urgent"])
    if not count:
        raise ValueError("The dataset contains no tickets.")
    return {"tickets": count, "urgent": urgent, "routine": count - urgent}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mode = commands.add_parser("mode", help="Explain the nine basic permission bits.")
    mode.add_argument("octal")
    report = commands.add_parser("report", help="Write the ticket counts as JSON.")
    report.add_argument("source", type=Path, nargs="?", default=SOURCE)
    args = parser.parse_args()

    try:
        if args.command == "mode":
            print(f"{args.octal} -> {decode_mode(args.octal)}")
        else:
            print(json.dumps(summarize_tickets(args.source)))
    except PermissionError:
        print(
            "Permission denied. Check file access and parent directory traversal.",
            file=sys.stderr,
        )
        return 3
    except FileNotFoundError:
        print("File not found. Check the path and its letter case.", file=sys.stderr)
        return 4
    except (OSError, ValueError, csv.Error) as error:
        print(f"Input error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
