"""Exercise both clients through a real loopback socket using synthetic data."""

import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anthropic

from main import RequestFailed, Result, load_lab_key, main, route_ticket, send_http, send_sdk
from mock_api import HOST, local_api

KEY = "lab-test-only"


class ConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / ".env"
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_missing_settings_generate_distinct_local_keys(self) -> None:
        first = load_lab_key(self.path)
        self.assertTrue(first.startswith("lab-"))
        self.assertNotEqual(first, load_lab_key(self.path))
        self.assertFalse(self.path.exists())

    def test_file_setting_does_not_change_process(self) -> None:
        self.path.write_text("LAB_API_KEY=lab-file\n", encoding="utf-8")
        self.assertEqual(load_lab_key(self.path), "lab-file")
        self.assertNotIn("LAB_API_KEY", os.environ)

    def test_process_setting_wins(self) -> None:
        self.path.write_text("LAB_API_KEY=lab-file\n", encoding="utf-8")
        os.environ["LAB_API_KEY"] = KEY
        self.assertEqual(load_lab_key(self.path), KEY)

    def test_rejects_blank_or_unexpected_values_without_echoing(self) -> None:
        for value in ("", " ", "unexpected", "lab-", "lab-bad\nheader"):
            with self.subTest(length=len(value)):
                os.environ["LAB_API_KEY"] = value
                with self.assertRaises(ValueError) as raised:
                    load_lab_key(self.path)
                if value.strip():
                    self.assertNotIn(value, str(raised.exception))

    def test_bare_name_is_a_configuration_error(self) -> None:
        self.path.write_text("LAB_API_KEY\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_lab_key(self.path)


@patch.dict(os.environ, {"LAB_API_KEY": KEY, "ANTHROPIC_CUSTOM_HEADERS": ""})
class MessageTests(unittest.TestCase):
    def test_same_result_over_both_clients(self) -> None:
        with local_api(KEY) as port:
            raw = send_http(port, KEY)
            sdk = send_sdk(port, KEY)
        self.assertEqual(raw, Result("Urgent", "end_turn", 12, 2))
        self.assertEqual(raw.total_tokens, 14)
        self.assertEqual(sdk, raw)

    def test_successful_http_can_contain_incomplete_text(self) -> None:
        with local_api(KEY) as port:
            for send in (send_http, send_sdk):
                result = send(port, KEY, max_tokens=1)
                self.assertEqual(result, Result("Urg", "max_tokens", 12, 1))
                self.assertEqual(route_ticket(result), "Manual review")

    def test_routing_checks_both_label_and_stop_reason(self) -> None:
        for label in ("Urgent", "Normal"):
            self.assertEqual(route_ticket(Result(label, "end_turn", 12, 2)), label)
            self.assertEqual(route_ticket(Result(label, "max_tokens", 12, 2)), "Manual review")
        for label in ("", "Unknown", "Urgent or Normal"):
            self.assertEqual(route_ticket(Result(label, "end_turn", 12, 2)), "Manual review")

    def test_invalid_limit_including_boolean(self) -> None:
        with local_api(KEY) as port:
            for limit in (0, -1, True, 1.5):
                with self.subTest(limit=limit), self.assertRaises(RequestFailed) as raised:
                    send_http(port, KEY, max_tokens=limit)
                self.assertEqual(raised.exception.status, 400)

    def test_malformed_json_and_invalid_messages(self) -> None:
        with local_api(KEY) as port:
            for body in (b"{", b"null", b'{"model":"x","messages":[],"max_tokens":2}'):
                connection = HTTPConnection(HOST, port, timeout=5)
                try:
                    connection.request("POST", "/v1/messages", body, {"x-api-key": KEY})
                    self.assertEqual(connection.getresponse().status, 400)
                finally:
                    connection.close()

    def test_authentication_and_permission_are_separate(self) -> None:
        with local_api(KEY) as port:
            with self.assertRaises(RequestFailed) as wrong:
                send_http(port, "lab-incorrect")
            with self.assertRaises(RequestFailed) as denied:
                send_http(port, KEY, model="restricted")
            self.assertEqual(wrong.exception.status, 401)
            self.assertEqual(denied.exception.status, 403)
            self.assertNotIn("lab-incorrect", str(wrong.exception))
            self.assertEqual(send_http(port, KEY), send_sdk(port, KEY))

    def test_sdk_converts_error_statuses_to_exceptions(self) -> None:
        with local_api(KEY) as port:
            with self.assertRaises(anthropic.AuthenticationError):
                send_sdk(port, "lab-incorrect")
            send_http(port, KEY)
            send_http(port, KEY)
            with self.assertRaises(anthropic.RateLimitError):
                send_sdk(port, KEY)

    def test_custom_provider_headers_are_rejected(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_CUSTOM_HEADERS": "example: private"}):
            with self.assertRaises(ValueError):
                send_sdk(0, KEY)

    def test_cli_shows_each_status_without_the_lab_key(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            main()
        text = output.getvalue()
        self.assertNotIn(KEY, text)
        for status in (400, 401, 403, 429):
            self.assertIn(f"HTTP {status}", text)


if __name__ == "__main__":
    unittest.main()
