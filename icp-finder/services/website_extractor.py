"""Fetch a small set of public pages and keep website text untrusted."""

from __future__ import annotations

import json
import logging
import re
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, UnicodeDammit
from requests.exceptions import SSLError

from config import get_settings
from models.schemas import ExplicitFacts, ExtractedPage, WebsiteExtraction
from utils.validators import ValidationError, assert_public_ip, normalize_public_url

logger = logging.getLogger(__name__)

Resolver = Callable[..., list]

_install_lock = threading.Lock()
_state = threading.local()
_PIN_INSTALLED = False

_PAGE_HINTS = (
    ("pricing", "pricing", 100),
    ("plans", "pricing", 80),
    ("about", "about", 90),
    ("company", "about", 70),
    ("product", "products", 90),
    ("platform", "products", 75),
    ("feature", "features", 85),
    ("solution", "solutions", 85),
    ("service", "services", 80),
    ("customer", "customers", 80),
    ("industr", "customers", 60),
    ("use-case", "solutions", 70),
    ("usecase", "solutions", 70),
)
_SKIP_TOKENS = (
    "login",
    "sign-in",
    "signin",
    "signup",
    "sign-up",
    "register",
    "cart",
    "checkout",
    "account",
    "privacy",
    "terms",
    "cookie",
    "legal",
    "blog",
    "careers",
    "jobs",
    "press",
    "wp-json",
    "wp-admin",
    "cdn-cgi",
)
_SKIP_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".zip",
    ".mp4",
    ".css",
    ".js",
    ".xml",
    ".json",
}
_PRICE_LINE = re.compile(
    r"(\$|€|£)\s?\d|\b\d[\d,]*\s?(usd|eur|gbp)\b|\b(per\s+(month|year|user|seat)|free trial|contact sales)\b",
    re.IGNORECASE,
)


class ExtractionError(Exception):
    """A public page could not be read safely."""


@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    status: int
    content_type: str
    body: bytes


def _install_ip_pin() -> None:
    """Force later DNS lookups on this thread to the IP that already passed the check.

    urllib3 resolves the host again inside its own connection helper. Replacing
    getaddrinfo keeps that second lookup from switching to a private address,
    while TLS still uses the original hostname.
    """
    global _PIN_INSTALLED
    with _install_lock:
        if _PIN_INSTALLED:
            return
        original = socket.getaddrinfo

        def getaddrinfo(host, port, *args, **kwargs):
            pins = getattr(_state, "pins", None) or {}
            key = str(host).strip("[]").rstrip(".")
            pinned = pins.get(key)
            if not pinned:
                return original(host, port, *args, **kwargs)
            import ipaddress

            address = ipaddress.ip_address(pinned)
            family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
            sockaddr = (pinned, port, 0, 0) if address.version == 6 else (pinned, port)
            return [(family, socket.SOCK_STREAM, 6, "", sockaddr)]

        socket.getaddrinfo = getaddrinfo
        _PIN_INSTALLED = True


def _read_limited(response: requests.Response, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise ExtractionError(f"The response was larger than {limit} bytes and was stopped.")
        chunks.append(chunk)
    return b"".join(chunks)


def resolve_public_ips(host: str, port: int, resolver: Resolver = socket.getaddrinfo) -> list[str]:
    """Return public addresses for a host. Any private address rejects the host."""
    try:
        import ipaddress

        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        assert_public_ip(host)
        return [host]
    try:
        records = resolver(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ExtractionError(f"Could not resolve {host}.") from exc
    found: list[str] = []
    for record in records:
        address = str(record[4][0]).split("%", 1)[0]
        assert_public_ip(address)
        found.append(address)
    if not found:
        raise ExtractionError(f"Could not resolve {host}.")
    import ipaddress

    unique = sorted(set(found), key=lambda item: (ipaddress.ip_address(item).version, item))
    return unique


def fetch_public(
    url: str,
    *,
    max_bytes: int,
    timeout: tuple[float, float],
    user_agent: str,
    max_redirects: int,
    html_only: bool,
    resolver: Resolver = socket.getaddrinfo,
    before_request: Callable[[str], None] | None = None,
) -> FetchResult:
    """GET one URL, revalidating DNS and the destination after every redirect."""
    _install_ip_pin()
    current = normalize_public_url(url)
    session = requests.Session()
    session.trust_env = False
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8,*/*;q=0.1",
        }
    )
    hops = 0
    try:
        while True:
            if hops > max_redirects:
                raise ExtractionError("The website redirected too many times.")
            if before_request is not None:
                before_request(current)
            parsed = urlparse(current)
            host = parsed.hostname or ""
            port = 443 if parsed.scheme == "https" else 80
            pinned = resolve_public_ips(host, port, resolver)[0]
            try:
                _state.pins = {host: pinned}
                response = session.get(
                    current,
                    allow_redirects=False,
                    timeout=timeout,
                    stream=True,
                )
            except requests.Timeout as exc:
                raise ExtractionError(f"The request to {current} timed out.") from exc
            except SSLError as exc:
                raise ExtractionError(
                    f"The TLS certificate for {current} could not be verified."
                ) from exc
            except requests.RequestException as exc:
                raise ExtractionError(f"The request to {current} failed.") from exc
            finally:
                _state.pins = {}
            try:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location", "").strip()
                    if not location or location.lower().startswith(("javascript:", "data:", "file:")):
                        raise ExtractionError("The website returned an unsupported redirect.")
                    current = normalize_public_url(urljoin(current, location))
                    hops += 1
                    continue
                if response.status_code >= 400:
                    raise ExtractionError(f"The website returned HTTP {response.status_code} for {current}.")
                body = _read_limited(response, max_bytes)
                content_type = response.headers.get("Content-Type", "")
            finally:
                response.close()
            if html_only and not _looks_like_html(content_type, body):
                raise ExtractionError(f"{current} is not an HTML page.")
            return FetchResult(
                requested_url=url,
                final_url=current,
                status=response.status_code,
                content_type=content_type,
                body=body,
            )
    finally:
        session.close()


def _looks_like_html(content_type: str, body: bytes) -> bool:
    media = content_type.split(";", 1)[0].strip().lower()
    if media in {"text/html", "application/xhtml+xml"}:
        return True
    if media and media not in {"text/plain", "application/octet-stream"}:
        return False
    sample = body.lstrip()[:200].lower()
    return sample.startswith((b"<!doctype html", b"<html", b"<?xml"))


def _decode(body: bytes) -> str:
    markup = UnicodeDammit(body).unicode_markup
    if markup:
        return markup
    return body.decode("utf-8", errors="replace")


def _clean(text: str, limit: int) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    text = "".join(char for char in text if char in "\n\t" or ord(char) >= 32)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:limit]


def _same_site(left: str, right: str) -> bool:
    def root(host: str) -> str:
        host = host.lower().rstrip(".")
        return host[4:] if host.startswith("www.") else host

    return root(urlparse(left).hostname or "") == root(urlparse(right).hostname or "")


def _robots_parser(origin_url: str, settings, warnings: list[str]) -> RobotFileParser:
    parsed = urlparse(origin_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = RobotFileParser()
    try:
        fetched = fetch_public(
            robots_url,
            max_bytes=min(settings.max_response_bytes, 500_000),
            timeout=settings.timeout,
            user_agent=settings.user_agent,
            max_redirects=settings.max_redirects,
            html_only=False,
        )
        text = _decode(fetched.body)
        if "<html" in text[:500].lower():
            warnings.append("robots.txt was not plain text. Pages were allowed by default.")
            text = ""
    except (ExtractionError, ValidationError):
        warnings.append("robots.txt could not be read. Pages were allowed by default.")
        text = ""
    parser.parse(text.splitlines())
    return parser


def _allowed(parser: RobotFileParser, url: str, user_agent: str) -> bool:
    try:
        return parser.can_fetch(user_agent, url)
    except Exception:
        logger.warning("robots.txt check failed for %s", url)
        return False


def _classify(url: str, anchor: str) -> tuple[str, int]:
    haystack = f"{urlparse(url).path} {anchor}".lower()
    best_kind = "other"
    best_score = 0
    for token, kind, score in _PAGE_HINTS:
        if token in haystack and score > best_score:
            best_kind = kind
            best_score = score
    return best_kind, best_score


def _candidate_links(html: str, base_url: str) -> list[tuple[str, str, int]]:
    soup = _soup(html)
    ranked: dict[str, tuple[str, int]] = {}
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href", "")).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute = normalize_or_skip(urljoin(base_url, href))
        if absolute is None or not _same_site(base_url, absolute):
            continue
        path = urlparse(absolute).path.lower()
        if any(path.endswith(ext) for ext in _SKIP_EXTENSIONS):
            continue
        if any(token in path for token in _SKIP_TOKENS):
            continue
        label = " ".join(anchor.get_text(" ", strip=True).split())
        kind, score = _classify(absolute, label)
        if score <= 0:
            continue
        current = ranked.get(absolute)
        if current is None or score > current[1]:
            ranked[absolute] = (kind, score)
    ordered = sorted(ranked.items(), key=lambda item: (-item[1][1], len(item[0])))
    return [(url, kind, score) for url, (kind, score) in ordered]


def normalize_or_skip(url: str) -> str | None:
    try:
        return normalize_public_url(url)
    except ValidationError:
        return None


def _soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


def _soup_text(html: str) -> str:
    soup = _soup(html)
    for tag in soup(["script", "style", "noscript", "template", "svg", "form"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def _page_text(html: str, url: str) -> str:
    import trafilatura

    extracted = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=True,
    ) or ""
    if len(extracted) >= 200:
        return _clean(extracted, 8000)
    fallback = _soup_text(html)
    chosen = fallback if len(fallback) > len(extracted) else extracted
    return _clean(chosen, 8000)


def _meta(soup: BeautifulSoup, key: str) -> str:
    tag = soup.find("meta", property=key) or soup.find("meta", attrs={"name": key})
    if tag is None:
        return ""
    return " ".join(str(tag.get("content", "")).split())


def _structured_data(soup: BeautifulSoup) -> list[str]:
    found: list[str] = []

    def walk(node, depth: int = 0) -> None:
        if len(found) >= 5 or depth > 6:
            return
        if isinstance(node, list):
            for item in node[:20]:
                walk(item, depth + 1)
            return
        if not isinstance(node, dict):
            return
        raw_type = node.get("@type", "")
        if isinstance(raw_type, list):
            type_name = ", ".join(str(item) for item in raw_type[:3])
        else:
            type_name = str(raw_type)
        interesting = ("organization", "corporation", "product", "software", "service", "offer")
        if any(token in type_name.lower() for token in interesting):
            name = node.get("name") if isinstance(node.get("name"), str) else ""
            description = node.get("description") if isinstance(node.get("description"), str) else ""
            if name or description:
                found.append(_clean(f"{type_name}: {name}. {description}", 300))
        for key in ("@graph", "publisher", "brand", "mainEntity"):
            if key in node:
                walk(node[key], depth + 1)

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text() or ""
        if not raw or len(raw) > 100_000:
            continue
        try:
            walk(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return found


def _headings(soup: BeautifulSoup) -> list[str]:
    headings: list[str] = []
    for tag in soup.find_all(["h1", "h2"]):
        text = " ".join(tag.get_text(" ", strip=True).split())
        if text and text not in headings:
            headings.append(text[:160])
        if len(headings) >= 15:
            break
    return headings


def _pricing_snippets(text: str, kind: str) -> list[str]:
    snippets: list[str] = []
    for line in text.splitlines():
        compact = " ".join(line.split())
        if not compact or len(compact) > 180:
            continue
        if _PRICE_LINE.search(compact):
            snippets.append(compact)
        if len(snippets) >= 8:
            break
    if kind == "pricing" and not snippets:
        for line in text.splitlines():
            compact = " ".join(line.split())
            if 20 <= len(compact) <= 180:
                snippets.append(compact)
            if len(snippets) >= 3:
                break
    return snippets


def _build_page(fetched: FetchResult, kind: str) -> ExtractedPage:
    html = _decode(fetched.body)
    soup = _soup(html)
    title = _meta(soup, "og:title")
    if not title and soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())
    return ExtractedPage(
        url=fetched.requested_url,
        final_url=fetched.final_url,
        kind=kind,
        title=_clean(title, 180),
        text=_page_text(html, fetched.final_url),
    )


def _explicit_facts(pages: list[tuple[ExtractedPage, str]]) -> ExplicitFacts:
    facts = ExplicitFacts(page_urls=[page.final_url for page, _html in pages])
    descriptions: list[str] = []
    headings: list[str] = []
    snippets: list[str] = []
    structured: list[str] = []
    for page, html in pages:
        soup = _soup(html)
        if not facts.company_name:
            facts.company_name = _clean(_meta(soup, "og:site_name"), 120)
            if facts.company_name:
                facts.company_name_url = page.final_url
        for key in ("description", "og:description"):
            description = _clean(_meta(soup, key), 400)
            if description and description not in descriptions:
                descriptions.append(description)
        for heading in _headings(soup):
            if heading not in headings:
                headings.append(heading)
        for item in _structured_data(soup):
            if item not in structured:
                structured.append(item)
            if not facts.company_name and item.lower().startswith(("organization", "corporation")):
                name = item.split(":", 1)[-1].split(".", 1)[0].strip()
                if name:
                    facts.company_name = _clean(name, 120)
                    facts.company_name_url = page.final_url
        for snippet in _pricing_snippets(page.text, page.kind):
            if snippet not in snippets:
                snippets.append(snippet)
    facts.meta_descriptions = descriptions[:6]
    facts.headings = headings[:15]
    facts.pricing_snippets = snippets[:8]
    facts.structured_data = structured[:5]
    return facts


def extract_website(raw_url: str) -> WebsiteExtraction:
    """Read the homepage and up to four related public pages."""
    settings = get_settings()
    start = normalize_public_url(raw_url)
    warnings: list[str] = []
    robots_cache: dict[str, RobotFileParser] = {}

    def parser_for(url: str) -> RobotFileParser:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in robots_cache:
            robots_cache[origin] = _robots_parser(url, settings, warnings)
        return robots_cache[origin]

    def guard(url: str) -> None:
        if not _allowed(parser_for(url), url, settings.user_agent):
            raise ExtractionError("This website's robots.txt disallows automated access to that page.")

    home = fetch_public(
        start,
        max_bytes=settings.max_response_bytes,
        timeout=settings.timeout,
        user_agent=settings.user_agent,
        max_redirects=settings.max_redirects,
        html_only=True,
        before_request=guard,
    )
    home_html = _decode(home.body)
    pages: list[tuple[ExtractedPage, str]] = [(_build_page(home, "homepage"), home_html)]
    seen = {home.final_url}

    for url, kind, _score in _candidate_links(home_html, home.final_url):
        if len(pages) >= settings.max_pages:
            break
        if url in seen:
            continue
        if not _allowed(parser_for(url), url, settings.user_agent):
            warnings.append(f"Skipped {url} because robots.txt disallows it.")
            continue
        try:
            fetched = fetch_public(
                url,
                max_bytes=settings.max_response_bytes,
                timeout=settings.timeout,
                user_agent=settings.user_agent,
                max_redirects=settings.max_redirects,
                html_only=True,
                before_request=guard,
            )
        except (ExtractionError, ValidationError) as exc:
            warnings.append(f"Skipped {url}: {exc}")
            continue
        if fetched.final_url in seen:
            continue
        if not _same_site(home.final_url, fetched.final_url):
            warnings.append(f"Skipped {fetched.final_url} because it left the company website.")
            continue
        seen.add(url)
        seen.add(fetched.final_url)
        pages.append((_build_page(fetched, kind), _decode(fetched.body)))

    extracted_pages = [page for page, _html in pages]
    if not any(page.text for page in extracted_pages):
        raise ExtractionError("The website did not return readable public text.")
    if len(extracted_pages) == 1:
        warnings.append(
            "Only the homepage had readable HTML. Browser-only pages are not executed, so the profile may be incomplete."
        )
    facts = _explicit_facts(pages)
    logger.info("Extracted %s pages from %s", len(extracted_pages), home.final_url)
    return WebsiteExtraction(
        input_url=start,
        final_url=home.final_url,
        pages=extracted_pages,
        explicit_facts=facts,
        warnings=warnings,
    )
