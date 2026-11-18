"""Public-URL checks that run before any socket is opened."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit, urlunsplit

class ValidationError(ValueError):
    """The URL is missing, malformed, or not a public website."""


_BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata.google",
}
_BLOCKED_SUFFIXES = (
    ".local",
    ".localhost",
    ".internal",
    ".localdomain",
    ".home.arpa",
    ".lan",
    ".corp",
    ".home",
)
_BLOCKED_NETWORKS = [
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("255.255.255.255/32"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
    ipaddress.ip_network("2001:db8::/32"),
]
_IP_FLAGS = (
    "is_private",
    "is_loopback",
    "is_link_local",
    "is_reserved",
    "is_multicast",
    "is_unspecified",
)


def assert_public_ip(value: str) -> None:
    """Reject private, loopback, link-local, reserved, and non-global addresses."""
    try:
        address = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError as exc:
        raise ValidationError("The address is not a valid IP.") from exc
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        assert_public_ip(str(address.ipv4_mapped))
        return
    if any(address in network for network in _BLOCKED_NETWORKS):
        raise ValidationError("That address is not a public website.")
    if any(getattr(address, flag, False) for flag in _IP_FLAGS):
        raise ValidationError("That address is not a public website.")
    if hasattr(address, "is_global") and not address.is_global:
        raise ValidationError("That address is not a public website.")


def _ip_literal(host: str) -> str | None:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    if re.fullmatch(r"\d{1,10}", host):
        number = int(host)
        if 0 <= number <= 0xFFFFFFFF:
            return str(ipaddress.IPv4Address(number))
    if re.fullmatch(r"0x[0-9a-fA-F]{1,8}", host):
        number = int(host, 16)
        if 0 <= number <= 0xFFFFFFFF:
            return str(ipaddress.IPv4Address(number))
    return None


def assert_safe_hostname(host: str) -> str:
    """Return a normalized ASCII hostname, or raise ValidationError."""
    candidate = host.strip().lower().rstrip(".")
    if not candidate or len(candidate) > 253 or "%" in candidate or "\\" in candidate:
        raise ValidationError("Enter a public website host.")
    try:
        ascii_host = candidate.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValidationError("The website host is not valid.") from exc
    if ascii_host in _BLOCKED_HOSTS or ascii_host.endswith(_BLOCKED_SUFFIXES):
        raise ValidationError("That host is not a public website.")
    literal = _ip_literal(ascii_host)
    if literal is not None:
        assert_public_ip(literal)
        return literal
    if re.fullmatch(r"(?:\d+\.)+\d+", ascii_host):
        try:
            dotted = str(ipaddress.ip_address(ascii_host))
        except ValueError as exc:
            raise ValidationError("That address is not a public website.") from exc
        assert_public_ip(dotted)
        return dotted
    labels = ascii_host.split(".")
    if len(labels) < 2 or any(not label or len(label) > 63 for label in labels):
        raise ValidationError("Enter a full public website domain.")
    if not re.fullmatch(r"[a-z0-9.-]+", ascii_host):
        raise ValidationError("The website host contains unsupported characters.")
    return ascii_host


def normalize_public_url(raw: str) -> str:
    """Canonicalize a user-supplied URL and reject non-public targets.

    DNS is intentionally not contacted here. Callers re-check every resolved
    address, including addresses discovered after a redirect.
    """
    if raw is None:
        raise ValidationError("Enter a company website URL.")
    text = raw.strip()
    if not text:
        raise ValidationError("Enter a company website URL.")
    if len(text) > 2048 or any(char in text for char in "\\\r\n\t"):
        raise ValidationError("That URL cannot be fetched.")
    if "://" not in text:
        text = "https://" + text
    parts = urlsplit(text)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValidationError("Only public http and https websites are supported.")
    if parts.username or parts.password:
        raise ValidationError("URLs with embedded credentials are not allowed.")
    if parts.hostname is None:
        raise ValidationError("Enter a website URL that includes a host.")
    host = assert_safe_hostname(parts.hostname)
    if parts.port is None:
        port = 443 if scheme == "https" else 80
    else:
        port = parts.port
    expected = 443 if scheme == "https" else 80
    if port != expected:
        raise ValidationError("Only the standard ports 80 and 443 are allowed.")
    path = parts.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    query = parts.query
    netloc = f"[{host}]" if ":" in host else host
    return urlunsplit((scheme, netloc, path, query, ""))
