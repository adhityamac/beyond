"""Safe web-page reader with SSRF protection and HTML text extraction."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from beyond.tools.meta import tool

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_MAX_REDIRECTS = 3
_DEFAULT_TIMEOUT_S = 10.0
_WHITESPACE_RE = re.compile(r"\s+")
_IGNORED_TAGS = frozenset({"script", "style", "noscript"})
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)
_TEXT_MEDIA_TYPES = frozenset(
    {
        "application/javascript",
        "application/json",
        "application/xml",
    }
)


def _collapse_whitespace(text: str) -> str:
    """Collapse consecutive whitespace into single spaces and strip ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def _is_public_ip_obj(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if ``ip`` is a globally routable public IP address."""
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or not ip.is_global
    ):
        return False
    return True


def _validate_ip_string(raw_ip: str, hostname: str) -> None:
    """Validate that a resolved IP string is a public, non-restricted address."""
    if "%" in raw_ip:
        raise ValueError(
            f"Blocked scoped IP address {raw_ip!r} for host {hostname!r}."
        )
    try:
        ip = ipaddress.ip_address(raw_ip)
    except ValueError as exc:
        raise ValueError(
            f"Invalid resolved IP address {raw_ip!r} for host {hostname!r}."
        ) from exc

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        if not _is_public_ip_obj(ip.ipv4_mapped):
            raise ValueError(
                f"Blocked non-public IP address {raw_ip!r} for host {hostname!r}."
            )

    if not _is_public_ip_obj(ip):
        raise ValueError(
            f"Blocked non-public IP address {raw_ip!r} for host {hostname!r}."
        )


def validate_public_url(
    url: str,
    resolver: Callable[..., list[Any]] | None = None,
) -> str:
    """Validate that ``url`` is an http/https URL resolving only to public IPs.

    Args:
        url: Target URL to validate.
        resolver: Optional DNS resolver callable matching ``socket.getaddrinfo``.

    Returns:
        The stripped, validated URL string.

    Raises:
        ValueError: If the URL is malformed, uses a disallowed scheme, targets
            localhost, fails DNS resolution, or resolves to any non-public IP.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL must not be empty.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Unsupported URL scheme {parsed.scheme!r}. Only http and https are allowed."
        )

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL must include a valid hostname.")

    # Validate port range if explicitly provided.
    _ = parsed.port

    hostname_lower = hostname.rstrip(".").lower()
    if hostname_lower == "localhost" or hostname_lower.endswith(".localhost"):
        raise ValueError(f"Blocked localhost URL: {hostname!r}.")

    # Reject IP literals immediately if they are non-public before DNS lookup.
    try:
        ipaddress.ip_address(hostname.split("%", 1)[0])
    except ValueError:
        pass
    else:
        _validate_ip_string(hostname, hostname)

    resolve_fn = resolver or socket.getaddrinfo
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_info = resolve_fn(hostname, port)
    except OSError as exc:
        raise ValueError(f"Could not resolve host {hostname!r}: {exc}") from exc

    if not addr_info:
        raise ValueError(f"No addresses resolved for host {hostname!r}.")

    for entry in addr_info:
        sockaddr = entry[4]
        if not sockaddr:
            raise ValueError(f"Malformed DNS entry for host {hostname!r}.")
        _validate_ip_string(str(sockaddr[0]), hostname)

    return cleaned


class _TextExtractor(HTMLParser):
    """HTMLParser subclass that extracts visible text while skipping script/style/noscript."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in _IGNORED_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag_lower in _BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag_lower = tag.lower()
        if self._skip_depth == 0 and tag_lower in _BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in _IGNORED_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
        elif self._skip_depth == 0 and tag_lower in _BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        """Return extracted text with collapsed whitespace."""
        return _collapse_whitespace("".join(self._chunks))


def html_to_text(html: str) -> str:
    """Extract clean readable text from HTML, stripping script/style/noscript."""
    if not html:
        return ""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate ``text`` cleanly to at most ``max_chars`` characters."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]

    cutoff = max_chars - 3
    truncated = text[:cutoff].rstrip()
    last_space = truncated.rfind(" ")
    if last_space > len(truncated) // 2:
        truncated = truncated[:last_space].rstrip()
    return f"{truncated}..."


def _extract_response_text(response: httpx.Response) -> str:
    """Extract clean text from an HTTP response based on its Content-Type."""
    content_type = response.headers.get("content-type", "")
    media_type = content_type.split(";", 1)[0].strip().lower()

    if "html" in media_type:
        return html_to_text(response.text)

    if (
        not media_type
        or media_type.startswith("text/")
        or media_type in _TEXT_MEDIA_TYPES
        or media_type.endswith("+xml")
        or media_type.endswith("+json")
    ):
        return _collapse_whitespace(response.text)

    raise ValueError(f"Unsupported content type: {media_type!r}.")


@tool(tier=0, group="web", timeout=20.0)
def fetch_webpage(
    url: str,
    max_chars: int = 4000,
    transport: Any = None,
    resolver: Callable[..., list[Any]] | None = None,
) -> str:
    """Fetch a public web page safely and return clean truncated text.

    Validates the initial URL and up to 3 redirect targets against SSRF rules
    before making each request.

    Args:
        url: Public ``http`` or ``https`` URL to fetch.
        max_chars: Maximum number of characters to return (must be >= 1).
        transport: Optional ``httpx`` transport (e.g. ``httpx.MockTransport``).
        resolver: Optional DNS resolver callable matching ``socket.getaddrinfo``.

    Returns:
        Clean extracted text truncated to at most ``max_chars`` characters.

    Raises:
        ValueError: If ``max_chars`` is non-positive, the URL or any redirect
            target is blocked/invalid, redirects exceed 3 hops, or content type
            is unsupported.
        httpx.HTTPError: If the HTTP request fails or returns a 4xx/5xx status.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1.")

    current_url = validate_public_url(url, resolver=resolver)

    with httpx.Client(
        timeout=_DEFAULT_TIMEOUT_S,
        follow_redirects=False,
        transport=transport,
    ) as client:
        for hop in range(_MAX_REDIRECTS + 1):
            response = client.get(current_url)
            if 300 <= response.status_code < 400:
                location = response.headers.get("location")
                if not location:
                    raise ValueError(
                        f"Redirect ({response.status_code}) missing Location header."
                    )
                if hop >= _MAX_REDIRECTS:
                    raise ValueError(
                        f"Too many redirects (exceeded {_MAX_REDIRECTS} hops)."
                    )
                next_url = urljoin(current_url, location)
                current_url = validate_public_url(next_url, resolver=resolver)
                continue

            response.raise_for_status()
            text = _extract_response_text(response)
            return _truncate_text(text, max_chars)

    raise ValueError(f"Too many redirects (exceeded {_MAX_REDIRECTS} hops).")


def make_web_reader_tool() -> Callable[[str, int], str]:
    """Return an Ollama-compatible ``fetch_webpage`` tool without internal parameters."""

    @tool(tier=0, group="web", timeout=20.0, name="fetch_webpage")
    def fetch_webpage_tool(url: str, max_chars: int = 4000) -> str:
        """Fetch a public web page safely and return clean truncated text.

        Args:
            url: Public ``http`` or ``https`` URL to fetch.
            max_chars: Maximum number of characters to return (must be >= 1).
        """
        return fetch_webpage(url=url, max_chars=max_chars)

    fetch_webpage_tool.__name__ = "fetch_webpage"
    return fetch_webpage_tool
