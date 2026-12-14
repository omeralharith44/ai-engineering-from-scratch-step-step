"""The application tests require only Python and a loopback connection."""

import json
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import check_db
from main import Handler, load_tickets, parse_threshold, report


class TicketTests(unittest.TestCase):
    def test_sample_matches_previous_lab(self) -> None:
        tickets = load_tickets()
        self.assertEqual(report(tickets, 0.7), {"threshold": 0.7, "total": 5, "urgent": ["T4", "T5"]})
        self.assertEqual(report(tickets, 0.9)["urgent"], ["T5"])

    def test_zero_one_and_exact_ties(self) -> None:
        scores = {"a": 0.0, "b": 1.0, "c": 0.7}
        self.assertEqual(report(scores, 0)["urgent"], ["a", "b", "c"])
        self.assertEqual(report(scores, 0.7)["urgent"], ["b", "c"])
        self.assertEqual(report(scores, 1)["urgent"], ["b"])

    def test_empty_batch(self) -> None:
        self.assertEqual(report({}, 0.5)["urgent"], [])

    def test_invalid_device_or_threshold(self) -> None:
        with self.assertRaises(ValueError):
            report({}, 0.7, "unknown")
        for threshold in (-1, 2, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                report({}, threshold)

    def test_rejects_invalid_csv(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            for row in (",0.8", "T1,", "T1", "T1,NaN", "T1,2", "T1,0.6,extra", "T1,0.1\nT1,0.9"):
                path.write_text("ticket,score\n" + row, encoding="utf-8")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    load_tickets(path)
            path.write_text("id,probability\nT1,0.7", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_tickets(path)

    def test_threshold_query(self) -> None:
        self.assertEqual(parse_threshold(""), 0.7)
        self.assertEqual(parse_threshold("threshold=0.75"), 0.75)
        for query in ("threshold=", "threshold=nan", "x=1", "threshold=0&threshold=1"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                parse_threshold(query)


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.worker = Thread(target=cls.server.serve_forever, args=(0.05,), daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def get(self, path: str) -> tuple[int, dict]:
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            client.request("GET", path)
            response = client.getresponse()
            self.assertEqual(response.getheader("Content-Type"), "application/json")
            return response.status, json.loads(response.read())
        finally:
            client.close()

    def test_health(self) -> None:
        self.assertEqual(self.get("/health"), (200, {"status": "ok"}))

    def test_query_results(self) -> None:
        status, data = self.get("/tickets?threshold=0.9")
        self.assertEqual(status, 200)
        self.assertEqual(data["urgent"], ["T5"])

    def test_invalid_request_and_missing_route(self) -> None:
        self.assertEqual(self.get("/tickets?threshold=1.5")[0], 400)
        self.assertEqual(self.get("/unknown")[0], 404)

    def test_missing_input_returns_unavailable(self) -> None:
        with patch("main.load_tickets", side_effect=FileNotFoundError):
            self.assertEqual(self.get("/health")[0], 503)
            self.assertEqual(self.get("/tickets")[0], 503)


class DatabaseTests(unittest.TestCase):
    def test_read_only_check_cannot_recreate_a_missing_collection(self) -> None:
        with patch("check_db.request", return_value={"result": {"collections": []}}) as request:
            with self.assertRaises(RuntimeError):
                check_db.check()
            request.assert_called_once_with("GET", "/collections")

    def test_waits_for_service_startup(self) -> None:
        data = {"result": {"collections": [{"name": "sample"}]}}
        with patch("check_db.request", side_effect=[ConnectionRefusedError, data]), patch("time.sleep"):
            self.assertEqual(check_db.collections(), {"sample"})

    def test_existing_collection_is_preserved(self) -> None:
        with patch("check_db.collections", return_value={check_db.COLLECTION}), \
                patch("check_db.request") as request, patch("builtins.print"):
            check_db.check(create=True)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
