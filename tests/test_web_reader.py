"""Tests for beyond.tools.web_reader SSRF protection, HTML parsing, and fetching."""

from __future__ import annotations

import socket
from typing import Any

import httpx
import pytest

from beyond.tools.web_reader import fetch_webpage, html_to_text, validate_public_url


def _make_resolver(mapping: dict[str, list[str]]):
    """Build a mock socket.getaddrinfo-compatible resolver."""

    def _resolve(host: str, port: int, *args: Any, **kwargs: Any) -> list[Any]:
        key = host.rstrip(".").lower()
        if key not in mapping:
            raise socket.gaierror(f"Name or service not known: {host}")
        results: list[Any] = []
        for ip in mapping[key]:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
            results.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr))
        return results

    return _resolve


PUBLIC_RESOLVER = _make_resolver(
    {
        "example.com": ["93.184.216.34"],
        "cdn.example.com": ["2606:2800:220:1:248:1893:25c8:1946"],
        "93.184.216.34": ["93.184.216.34"],
    }
)


def test_validate_public_url_allows_public_http_and_https() -> None:
    assert (
        validate_public_url("  https://example.com/path?q=1  ", resolver=PUBLIC_RESOLVER)
        == "https://example.com/path?q=1"
    )
    assert (
        validate_public_url("http://cdn.example.com:8080/", resolver=PUBLIC_RESOLVER)
        == "http://cdn.example.com:8080/"
    )
    assert (
        validate_public_url("https://93.184.216.34/index.html", resolver=PUBLIC_RESOLVER)
        == "https://93.184.216.34/index.html"
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "javascript:alert(1)",
        "gopher://example.com:70/",
        "data:text/plain,hello",
        "https:///missing-host",
        "http://localhost/admin",
        "https://LOCALHOST:8000/",
        "http://api.localhost/v1",
        "http://localhost./",
    ],
)
def test_validate_public_url_rejects_bad_schemes_hosts_and_localhost(
    bad_url: str,
) -> None:
    with pytest.raises(ValueError):
        validate_public_url(bad_url, resolver=PUBLIC_RESOLVER)


@pytest.mark.parametrize(
    "blocked_ip",
    [
        "127.0.0.1",
        "127.0.1.1",
        "::1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "100.64.0.1",
        "169.254.169.254",
        "fe80::1",
        "fe80::1%eth0",
        "fc00::1",
        "240.0.0.1",
        "224.0.0.1",
        "ff02::1",
        "0.0.0.0",
        "::",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
    ],
)
def test_validate_public_url_rejects_non_public_ips(blocked_ip: str) -> None:
    resolver = _make_resolver({"evil.example": [blocked_ip]})
    with pytest.raises(ValueError, match="Blocked"):
        validate_public_url("https://evil.example/data", resolver=resolver)

    # Also test IP literal directly in URL.
    host = f"[{blocked_ip}]" if ":" in blocked_ip else blocked_ip
    with pytest.raises(ValueError):
        validate_public_url(f"http://{host}/", resolver=resolver)


def test_validate_public_url_rejects_mixed_public_and_private_dns_records() -> None:
    mixed_resolver = _make_resolver({"rebind.example": ["93.184.216.34", "10.0.0.5"]})
    with pytest.raises(ValueError, match="Blocked"):
        validate_public_url("https://rebind.example/", resolver=mixed_resolver)


def test_validate_public_url_rejects_dns_failure_and_empty_records() -> None:
    with pytest.raises(ValueError, match="Could not resolve"):
        validate_public_url("https://nonexistent.example/", resolver=PUBLIC_RESOLVER)

    empty_resolver = _make_resolver({"empty.example": []})
    with pytest.raises(ValueError, match="No addresses resolved"):
        validate_public_url("https://empty.example/", resolver=empty_resolver)


def test_html_to_text_strips_script_style_noscript_and_collapses_whitespace() -> None:
    html = """
    <!doctype html>
    <html>
      <head>
        <title>Test   Page</title>
        <style>
          body { color: red; }
          .hidden { display: none; }
        </style>
        <SCRIPT type="text/javascript">
          console.log("should not appear");
          const x = 1 < 2;
        </SCRIPT>
      </head>
      <body>
        <script src="/app.js" />
        <noscript>Please enable JavaScript.</noscript>
        <h1>Hello &amp;   Welcome</h1>
        <p>First   paragraph.<br/>Second   line.</p>
        <ul><li>Item 1</li><li>Item 2</li></ul>
      </body>
    </html>
    """
    text = html_to_text(html)
    assert "should not appear" not in text
    assert "color: red" not in text
    assert "Please enable JavaScript" not in text
    assert text == "Test Page Hello & Welcome First paragraph. Second line. Item 1 Item 2"
    assert html_to_text("") == ""


def test_fetch_webpage_html_and_plain_text_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/article":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><body><style>.a{}</style><h1>News</h1><p>Body   text.</p></body></html>",
            )
        if request.url.path == "/plain":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                text="Line one\n\n   Line   two\t!",
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    html_result = fetch_webpage(
        "https://example.com/article",
        transport=transport,
        resolver=PUBLIC_RESOLVER,
    )
    assert html_result == "News Body text."

    plain_result = fetch_webpage(
        "https://example.com/plain",
        transport=transport,
        resolver=PUBLIC_RESOLVER,
    )
    assert plain_result == "Line one Line two !"


def test_fetch_webpage_truncates_cleanly() -> None:
    long_body = " ".join(f"word{i}" for i in range(100))
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text=long_body,
        )
    )

    truncated = fetch_webpage(
        "https://example.com/long",
        max_chars=30,
        transport=transport,
        resolver=PUBLIC_RESOLVER,
    )
    assert len(truncated) <= 30
    assert truncated.endswith("...")

    tiny = fetch_webpage(
        "https://example.com/long",
        max_chars=3,
        transport=transport,
        resolver=PUBLIC_RESOLVER,
    )
    assert len(tiny) == 3

    with pytest.raises(ValueError, match="max_chars"):
        fetch_webpage(
            "https://example.com/long",
            max_chars=0,
            transport=transport,
            resolver=PUBLIC_RESOLVER,
        )


def test_fetch_webpage_follows_up_to_3_public_redirects() -> None:
    visited: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/hop1"})
        if request.url.path == "/hop1":
            return httpx.Response(301, headers={"location": "https://cdn.example.com/hop2"})
        if request.url.path == "/hop2":
            return httpx.Response(307, headers={"location": "/final"})
        if request.url.path == "/final":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<p>Arrived safely</p>",
            )
        if request.url.path == "/too-many":
            return httpx.Response(302, headers={"location": "/start"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    result = fetch_webpage(
        "https://example.com/start",
        transport=transport,
        resolver=PUBLIC_RESOLVER,
    )
    assert result == "Arrived safely"
    assert len(visited) == 4

    with pytest.raises(ValueError, match="Too many redirects"):
        fetch_webpage(
            "https://example.com/too-many",
            transport=transport,
            resolver=PUBLIC_RESOLVER,
        )


@pytest.mark.parametrize(
    "evil_target",
    [
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8080/internal",
        "http://10.0.0.1/admin",
        "file:///etc/passwd",
    ],
)
def test_fetch_webpage_blocks_ssrf_redirect_targets(evil_target: str) -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"location": evil_target})

    transport = httpx.MockTransport(handler)
    with pytest.raises(ValueError):
        fetch_webpage(
            "https://example.com/redirect",
            transport=transport,
            resolver=PUBLIC_RESOLVER,
        )

    assert requested_urls == ["https://example.com/redirect"]


def test_fetch_webpage_rejects_binary_content_and_http_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pdf":
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.4",
            )
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    with pytest.raises(ValueError, match="Unsupported content type"):
        fetch_webpage(
            "https://example.com/pdf",
            transport=transport,
            resolver=PUBLIC_RESOLVER,
        )

    with pytest.raises(httpx.HTTPStatusError):
        fetch_webpage(
            "https://example.com/error",
            transport=transport,
            resolver=PUBLIC_RESOLVER,
        )
