"""Inspect the active interpreter and the ticket at the routing boundary."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TICKETS = {"T1": 0.20, "T2": 0.55, "T3": 0.68, "T4": 0.70, "T5": 0.93}


def project_environment(prefix: str, base_prefix: str) -> bool:
    """A nested lab environment is separate from the repository environment."""
    active = Path(prefix).resolve()
    return (
        active != Path(base_prefix).resolve() and active == (ROOT / ".venv").resolve()
    )


def check_unit_interval(value: float) -> None:
    if isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError("Scores and thresholds must be finite numbers in [0, 1].")


def is_urgent(score: float, threshold: float) -> bool:
    check_unit_interval(score)
    check_unit_interval(threshold)
    return score >= threshold


def select_tickets(tickets: dict[str, float], threshold: float) -> list[str]:
    if not tickets:
        check_unit_interval(threshold)
    return [ticket for ticket, score in tickets.items() if is_urgent(score, threshold)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()
    if not project_environment(sys.prefix, sys.base_prefix):
        print("Interpreter mismatch. Select the repository .venv.", file=sys.stderr)
        return 1

    try:
        urgent = select_tickets(TICKETS, args.threshold)
    except ValueError as error:
        parser.error(str(error))
    print("Interpreter: project .venv")
    print(f"Threshold: {args.threshold} | T4 urgent: {'T4' in urgent}")
    print(f"Urgent: {', '.join(urgent) or 'none'} ({len(urgent)}/{len(TICKETS)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
