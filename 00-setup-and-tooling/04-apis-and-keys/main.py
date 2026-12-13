"""Compare raw HTTP and a Python SDK against the same local Messages API."""

import json
import os
import re
import secrets
from dataclasses import dataclass
from http.client import HTTPConnection
from pathlib import Path

import anthropic
from dotenv import dotenv_values

from mock_api import HOST, MODEL, local_api

PROMPT = "Classify this support ticket as Urgent or Normal. Checkout is down."
ENV_FILE = Path(__file__).with_name(".env")
TIMEOUT = 5.0


def load_lab_key(path: Path = ENV_FILE) -> str:
    """Prefer the process setting, then the lesson file, then an ephemeral value."""
    key = os.getenv("LAB_API_KEY")
    if key is None:
        settings = dotenv_values(path, interpolate=False)
        if "LAB_API_KEY" not in settings:
            return "lab-" + secrets.token_hex(16)
        key = settings["LAB_API_KEY"]
    if not key or not re.fullmatch(r"lab-[a-zA-Z0-9_-]+", key):
        raise ValueError("Invalid LAB_API_KEY. Use the synthetic format in .env.example.")
    return key


@dataclass(frozen=True)
class Result:
    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def route_ticket(result: Result) -> str:
    """Only accept a complete response from the expected set of labels."""
    label = result.text.strip()
    if result.stop_reason == "end_turn" and label in {"Urgent", "Normal"}:
        return label
    return "Manual review"


class RequestFailed(Exception):
    """Report a status without copying request headers or response bodies."""

    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"HTTP {status}")


def send_http(port: int, key: str, *, model: str = MODEL, max_tokens: int = 64) -> Result:
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": PROMPT}],
    }
    connection = HTTPConnection(HOST, port, timeout=TIMEOUT)
    try:
        connection.request(
            "POST", "/v1/messages", body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": key},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RequestFailed(response.status)
        data = json.loads(response.read())
    finally:
        connection.close()

    text = "".join(block["text"] for block in data["content"] if block["type"] == "text")
    usage = data["usage"]
    return Result(text, data["stop_reason"], usage["input_tokens"], usage["output_tokens"])


def send_sdk(port: int, key: str, *, max_tokens: int = 64) -> Result:
    if os.getenv("ANTHROPIC_CUSTOM_HEADERS"):
        raise ValueError("Run this local lab without ANTHROPIC_CUSTOM_HEADERS.")
    with anthropic.Anthropic(
        api_key=key,
        base_url=f"http://{HOST}:{port}",
        http_client=anthropic.DefaultHttpxClient(trust_env=False, follow_redirects=False),
        max_retries=0,
        timeout=TIMEOUT,
    ) as client:
        message = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": PROMPT}],
        )
    text = "".join(block.text for block in message.content if block.type == "text")
    return Result(text, message.stop_reason, message.usage.input_tokens, message.usage.output_tokens)


def main() -> None:
    key = load_lab_key()
    with local_api(key) as port:
        print("Local Messages API | simulated model and token counts")
        raw = send_http(port, key)
        sdk = send_sdk(port, key)
        if raw != sdk:
            raise RuntimeError("The two clients produced different results.")
        for name, result in [("HTTP", raw), ("SDK", sdk)]:
            print(f"{name}: {result.text} | {result.stop_reason} | "
                  f"{result.input_tokens} in + {result.output_tokens} out = {result.total_tokens}")

        # Invalid requests are rejected before the allowance check.
        for label, candidate, options, expected in [
            ("invalid limit", key, {"max_tokens": 0}, 400),
            ("wrong key", key + "-wrong", {}, 401),
            ("restricted model", key, {"model": "restricted"}, 403),
            ("allowance exhausted", key, {}, 429),
        ]:
            try:
                send_http(port, candidate, **options)
            except RequestFailed as error:
                if error.status != expected:
                    raise
                print(f"{label}: {error}")
            else:
                raise RuntimeError(f"Expected HTTP {expected} for {label}.")

    # A fresh server gives this experiment its own request allowance.
    with local_api(key) as port:
        short = send_http(port, key, max_tokens=1)
        print(f"HTTP 200: {short.text} | {short.stop_reason} -> {route_ticket(short)}")


if __name__ == "__main__":
    main()
