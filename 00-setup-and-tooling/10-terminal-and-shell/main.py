"""Generate synthetic training logs or summarize a complete run from stdin."""

import argparse
import math
import re
import sys
import time
from collections.abc import Iterable

METRIC = re.compile(r"epoch=([0-9]+) loss=([0-9]+[.][0-9]+)")


def simulate(epochs: int, delay: float, fail_at: int | None) -> int:
    """Use a predictable curve to exercise a shell pipeline without training a model."""
    print(f"INFO simulation epochs={epochs}", file=sys.stderr, flush=True)
    for epoch in range(1, epochs + 1):
        if epoch == fail_at:
            print(
                f"ERROR interrupted before epoch={epoch}", file=sys.stderr, flush=True
            )
            return 3
        print(f"epoch={epoch} loss={1 / epoch:.4f}", flush=True)
        if delay and epoch < epochs:
            time.sleep(delay)
    return 0


def summarize(lines: Iterable[str], expected: int) -> str:
    """Require one well-formed line per epoch in order, including the last one."""
    count = 0
    first = last = 0.0
    for count, line in enumerate(lines, start=1):
        match = METRIC.fullmatch(line.rstrip("\r\n"))
        if match is None:
            raise ValueError(f"Invalid metric at line {count}.")
        if int(match[1]) != count:
            raise ValueError(f"Expected epoch {count}, received {match[1]}.")
        last = float(match[2])
        if not math.isfinite(last):
            raise ValueError(f"Non-finite loss at epoch {count}.")
        if count == 1:
            first = last
    if count != expected:
        raise ValueError(f"Expected {expected} epochs, received {count}.")
    return f"epochs={count} first={first:.4f} last={last:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "simulate", help="Write metrics to stdout and diagnostics to stderr."
    )
    run.add_argument("--epochs", type=int, default=100)
    run.add_argument("--delay", type=float, default=0.0, help="Seconds between rows.")
    run.add_argument(
        "--fail-at", type=int, help="Exit before emitting the specified epoch."
    )
    report = commands.add_parser("summarize", help="Check metrics read from stdin.")
    report.add_argument("--expected", type=int, default=100)
    args = parser.parse_args()

    if args.command == "simulate":
        if args.epochs < 1 or not math.isfinite(args.delay) or args.delay < 0:
            parser.error("Use positive epochs and a finite, nonnegative delay.")
        if args.fail_at is not None and not 1 <= args.fail_at <= args.epochs:
            parser.error("The interruption must be within the run.")
        return simulate(args.epochs, args.delay, args.fail_at)

    if args.expected < 1:
        parser.error("Expected count must be positive.")
    try:
        print(summarize(sys.stdin, args.expected))
    except ValueError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
