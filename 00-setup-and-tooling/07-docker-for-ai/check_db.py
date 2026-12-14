"""Check Compose service discovery and the survival of an empty lab collection."""

import argparse
import json
import time
from http.client import HTTPConnection, HTTPException

COLLECTION = "lab07_tickets"


def request(method: str, path: str, data: dict | None = None) -> dict:
    connection = HTTPConnection("qdrant", 6333, timeout=3)
    try:
        body = json.dumps(data) if data is not None else None
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Qdrant returned HTTP {response.status}.")
        return json.loads(response.read())
    finally:
        connection.close()


def collections() -> set[str]:
    """A running container may take a moment to accept connections."""
    for attempt in range(15):
        try:
            result = request("GET", "/collections")
            return {item["name"] for item in result["result"]["collections"]}
        except (OSError, HTTPException):
            if attempt == 14:
                raise
            time.sleep(1)
    raise RuntimeError("Qdrant did not become ready.")


def check(create: bool = False) -> None:
    names = collections()
    if create and COLLECTION not in names:
        request("PUT", f"/collections/{COLLECTION}", {"vectors": {"size": 2, "distance": "Cosine"}})
        names = collections()
    if COLLECTION not in names:
        raise RuntimeError("Missing lab collection. Initialize it once with --create.")
    print(f"qdrant:6333 | {COLLECTION} present")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="Create only the missing lab collection")
    check(parser.parse_args().create)
