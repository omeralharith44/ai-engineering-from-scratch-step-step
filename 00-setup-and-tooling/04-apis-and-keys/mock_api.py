"""A small loopback HTTP fixture for the Messages API. No model runs here."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from secrets import compare_digest
from threading import Thread

HOST = "127.0.0.1"
MODEL = "lab-ticket-router"


def valid_request(body: object) -> bool:
    """Accept one plain-text user message and a positive integer output limit."""
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        return False
    limit = body.get("max_tokens")
    messages = body.get("messages")
    if type(limit) is not int or limit <= 0:
        return False
    if not isinstance(messages, list) or len(messages) != 1:
        return False
    message = messages[0]
    return (
        isinstance(message, dict)
        and message.get("role") == "user"
        and isinstance(message.get("content"), str)
        and bool(message["content"].strip())
    )


@contextmanager
def local_api(key: str) -> Iterator[int]:
    """Start one isolated server with a two-request allowance for this run."""
    remaining = 2

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            """Keep request data out of the console."""

        def reply(self, status: int, data: dict) -> None:
            payload = json.dumps(data).encode("utf-8")
            self.send_response_only(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def fail(self, status: int, kind: str, message: str) -> None:
            self.reply(status, {"type": "error", "error": {"type": kind, "message": message}})

        def do_POST(self) -> None:
            nonlocal remaining
            self.connection.settimeout(5)
            # Drain the bounded request before closing, even for a rejected key.
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16_384:
                    raise ValueError
                payload = self.rfile.read(size)
            except ValueError:
                self.fail(400, "invalid_request_error", "Invalid body length.")
                return

            if self.path != "/v1/messages":
                self.fail(404, "not_found_error", "Unknown route.")
                return

            # The two clients use different header formats for the same lab key.
            auth = self.headers.get("Authorization", "")
            supplied = self.headers.get("x-api-key", "")
            if not supplied and auth.startswith("Bearer "):
                supplied = auth.removeprefix("Bearer ")
            if not compare_digest(supplied.encode(), key.encode()):
                self.fail(401, "authentication_error", "Invalid lab key.")
                return

            try:
                body = json.loads(payload)
            except ValueError:
                self.fail(400, "invalid_request_error", "Expected a small JSON body.")
                return

            if not valid_request(body):
                self.fail(400, "invalid_request_error", "Check the request fields.")
            elif body["model"] != MODEL:
                self.fail(403, "permission_error", "Model outside the lab scope.")
            elif remaining == 0:
                self.fail(429, "rate_limit_error", "Lab allowance exhausted.")
            else:
                remaining -= 1
                truncated = body["max_tokens"] == 1
                self.reply(200, {
                    "id": f"msg_lab_{2 - remaining}",
                    "type": "message",
                    "role": "assistant",
                    "model": MODEL,
                    "content": [{"type": "text", "text": "Urg" if truncated else "Urgent"}],
                    "stop_reason": "max_tokens" if truncated else "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 1 if truncated else 2},
                })

    with HTTPServer((HOST, 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()
