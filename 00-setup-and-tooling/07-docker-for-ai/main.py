"""Run the same ticket selection as a CLI or a small HTTP service."""

import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

DATA = Path(__file__).with_name("data") / "tickets.csv"
DEFAULT_THRESHOLD = 0.70


def probability(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError("Expected a number between 0 and 1.")
    return number


def load_tickets(path: Path = DATA) -> dict[str, float]:
    tickets = {}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["ticket", "score"]:
            raise ValueError("Expected ticket and score columns.")
        for row in reader:
            ticket = row["ticket"].strip()
            if not ticket or ticket in tickets or None in row:
                raise ValueError("Invalid row or duplicate ticket.")
            tickets[ticket] = probability(row["score"] or "")
    return tickets


def report(tickets: dict[str, float], threshold: float, device: str = "python") -> dict:
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold.")
    if device == "python":
        urgent = [ticket for ticket, score in tickets.items() if score >= threshold]
    elif device in ("cpu", "cuda"):
        import torch

        scores = torch.tensor(list(tickets.values()), dtype=torch.float64, device=device)
        mask = (scores >= threshold).tolist()
        urgent = [ticket for ticket, keep in zip(tickets, mask, strict=True) if keep]
    else:
        raise ValueError("Unknown device.")
    return {"threshold": threshold, "total": len(tickets), "urgent": urgent}


def parse_threshold(query: str) -> float:
    if not query:
        return DEFAULT_THRESHOLD
    params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=1)
    if set(params) != {"threshold"}:
        raise ValueError("Only the threshold parameter is supported.")
    return probability(params["threshold"][0])


class Handler(BaseHTTPRequestHandler):
    """Serve synthetic ticket IDs. The data directory is mounted read-only."""

    def reply(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        request = urlsplit(self.path)
        if request.path not in ("/health", "/tickets"):
            self.reply(404, {"error": "Unknown endpoint"})
            return
        try:
            threshold = parse_threshold(request.query)
        except ValueError:
            self.reply(400, {"error": "Use one threshold between 0 and 1"})
            return
        try:
            tickets = load_tickets()
        except (OSError, ValueError, csv.Error):
            self.reply(503, {"error": "Ticket data unavailable"})
            return
        if request.path == "/health":
            self.reply(200, {"status": "ok"})
        else:
            self.reply(200, report(tickets, threshold))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Run the standard-library HTTP service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--threshold", type=probability, default=DEFAULT_THRESHOLD)
    parser.add_argument("--device", choices=["python", "cpu", "cuda"], default="python")
    args = parser.parse_args()
    if args.serve:
        if args.device != "python" or args.threshold != DEFAULT_THRESHOLD:
            parser.error("Use --device and --threshold in CLI mode. HTTP uses a query parameter.")
        with ThreadingHTTPServer((args.host, 8000), Handler) as server:
            server.serve_forever()
    else:
        print(json.dumps(report(load_tickets(), args.threshold, args.device)))


if __name__ == "__main__":
    main()
