"""Public URL and DNS safety checks."""

from __future__ import annotations

import socket
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.website_extractor import ExtractionError, extract_website, resolve_public_ips
from utils.validators import ValidationError, assert_public_ip, normalize_public_url


class UrlSafetyTests(unittest.TestCase):
    def test_adds_https_and_drops_the_fragment(self) -> None:
        self.assertEqual(normalize_public_url("Example.com/about#team"), "https://example.com/about")

    def test_rejects_non_http_schemes_and_credentials(self) -> None:
        for raw in ("file:///etc/passwd", "javascript:alert(1)", "ftp://example.com", "https://user:pass@example.com"):
            with self.assertRaises(ValidationError):
                normalize_public_url(raw)

    def test_rejects_nonstandard_ports(self) -> None:
        with self.assertRaises(ValidationError):
            normalize_public_url("https://example.com:8443")

    def test_rejects_private_and_obfuscated_addresses(self) -> None:
        blocked = [
            "http://127.0.0.1",
            "http://10.1.2.3",
            "http://192.168.1.20",
            "http://172.16.0.4",
            "http://169.254.169.254",
            "http://[::1]/",
            "http://2130706433",
            "http://0x7f000001",
            "http://0177.0.0.1",
            "http://localhost",
            "http://metadata.google.internal",
            "http://printer.local",
            "http://192.0.2.10",
            "http://100.64.0.5",
        ]
        for raw in blocked:
            with self.assertRaises(ValidationError, msg=raw):
                normalize_public_url(raw)

    def test_allows_a_public_address_and_brackets_ipv6(self) -> None:
        self.assertEqual(normalize_public_url("https://1.1.1.1/path"), "https://1.1.1.1/path")
        self.assertEqual(
            normalize_public_url("https://[2001:4860:4860::8888]/"),
            "https://[2001:4860:4860::8888]/",
        )
        assert_public_ip("8.8.8.8")

    def test_mixed_dns_answers_are_rejected(self) -> None:
        def resolver(host, port, type):  # noqa: A002 - matches the socket signature used by the extractor
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.4", port)),
            ]

        with self.assertRaises(ValidationError):
            resolve_public_ips("example.com", 443, resolver)

    def test_failed_dns_is_an_extraction_error(self) -> None:
        def resolver(host, port, type):  # noqa: A002
            raise socket.gaierror("not found")

        with self.assertRaises(ExtractionError):
            resolve_public_ips("example.com", 443, resolver)

    def test_extract_stops_before_connecting_to_loopback(self) -> None:
        with self.assertRaises(ValidationError):
            extract_website("http://127.0.0.1")
        with self.assertRaises(ValidationError):
            extract_website("http://169.254.169.254/latest/meta-data/")

    def test_pinned_lookup_returns_the_validated_ip(self) -> None:
        from services.website_extractor import _install_ip_pin, _state

        _install_ip_pin()
        _state.pins = {"example.com": "1.1.1.1"}
        try:
            results = socket.getaddrinfo("example.com", 443)
        finally:
            _state.pins = {}
        self.assertEqual(results[0][4][0], "1.1.1.1")


if __name__ == "__main__":
    unittest.main()
