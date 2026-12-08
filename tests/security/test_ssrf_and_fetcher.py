"""Security tests for SSRF validation, DNS pinning, redirects, and streaming limits."""

import asyncio
import gzip
import socket
import ssl
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from src.core.models import NetworkErrorKind
from src.fetcher.safe_fetcher import SafeFetcher
from src.fetcher.ssrf import (
    SSRFError,
    validate_ip_address,
    validate_resolved_addresses,
    validate_url,
)


@pytest.mark.parametrize(
    "ip",
    [
        "93.184.216.34",
        "1.1.1.1",
        "2606:2800:220:1:248:1893:25c8:1946",
    ],
)
def test_public_ips_accepted(ip: str) -> None:
    """Globally routable IPv4 and IPv6 addresses pass validation."""
    parsed = validate_ip_address(ip)
    assert str(parsed) == ip


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "::1",
        "10.0.0.1",
        "172.16.5.4",
        "192.168.1.1",
        "fc00::1",
        "fd12:3456::1",
        "169.254.169.254",
        "fe80::1",
        "224.0.0.1",
        "240.0.0.1",
        "0.0.0.0",  # noqa: S104
        "::",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:10.0.0.1",
    ],
)
def test_prohibited_ips_rejected(ip: str) -> None:
    """Loopback, private, link-local, multicast, reserved, and mapped IPv6 IPs are rejected."""
    with pytest.raises(SSRFError):
        validate_ip_address(ip)


def test_mixed_public_and_private_dns_rejected() -> None:
    """Mixed public + private DNS records fail closed."""
    infos = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
    ]
    with pytest.raises(SSRFError):
        validate_resolved_addresses(infos)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://localhost/admin",
        "http://api.localhost:8080/",
        "http://printer.local/",
        "http://metadata.internal/",
        "http://user:pass@example.com/",
        "http://127.0.0.1:8080/search",
        "http://[::1]/",
    ],
)
def test_prohibited_urls_and_schemes_rejected(url: str) -> None:
    """Non-HTTP(S) schemes, local hostnames, credentials, and loopback URLs are rejected."""
    with pytest.raises(SSRFError):
        validate_url(url)


@pytest.mark.asyncio
async def test_dns_pinning_preserves_host_and_defends_rebinding() -> None:
    """SafeFetcher connects to the pinned IP and preserves Host + SNI even if DNS flips."""
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            text="<html><body><p>Hello world</p></body></html>",
        )

    dns_calls = 0

    async def fake_getaddrinfo(host, port, *args, **kwargs):
        nonlocal dns_calls
        dns_calls += 1
        if dns_calls == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        # A second lookup would rebind to loopback, but SafeFetcher only resolves once per hop.
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    fetcher = SafeFetcher(transport=httpx.MockTransport(handler))
    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", side_effect=fake_getaddrinfo):
        res = await fetcher.fetch("https://example.com/article?id=1")

    assert res.success is True
    assert res.pinned_ip == "93.184.216.34"
    assert dns_calls == 1
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.url.host == "93.184.216.34"
    assert req.headers["Host"] == "example.com"
    assert req.extensions["sni_hostname"] == "example.com"


@pytest.mark.asyncio
async def test_redirects_validated_and_limited() -> None:
    """Valid redirects succeed; redirects to private IPs, bad schemes, or >3 hops fail."""
    def redirect_to_private(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/secret"})

    def redirect_to_file(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "file:///etc/passwd"})

    hop = 0

    def redirect_loop(request: httpx.Request) -> httpx.Response:
        nonlocal hop
        hop += 1
        return httpx.Response(302, headers={"Location": f"https://example.com/step{hop}"})

    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
        f1 = SafeFetcher(transport=httpx.MockTransport(redirect_to_private))
        r1 = await f1.fetch("https://example.com/start")
        assert r1.success is False
        assert r1.error_kind == NetworkErrorKind.SSRF_BLOCKED
        assert "127.0.0.1" not in (r1.error_message or "")

        f2 = SafeFetcher(transport=httpx.MockTransport(redirect_to_file))
        r2 = await f2.fetch("https://example.com/start")
        assert r2.success is False
        assert r2.error_kind == NetworkErrorKind.SSRF_BLOCKED

        f3 = SafeFetcher(max_redirects=3, transport=httpx.MockTransport(redirect_loop))
        r3 = await f3.fetch("https://example.com/start")
        assert r3.success is False
        assert r3.error_kind == NetworkErrorKind.HTTP_STATUS
        assert r3.redirect_count == 3


@pytest.mark.asyncio
async def test_streaming_size_limit_and_decompression_bomb() -> None:
    """Oversized raw streams and small gzipped bombs exceeding decompressed cap are aborted."""
    big_plain = b"a" * 2048
    small_gz_bomb = gzip.compress(b"x" * 5000)
    assert len(small_gz_bomb) < 1024

    def plain_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/plain"}, content=big_plain)

    def gzip_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/plain", "Content-Encoding": "gzip"},
            content=small_gz_bomb,
        )

    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
        f_plain = SafeFetcher(max_response_bytes=1024, transport=httpx.MockTransport(plain_handler))
        r_plain = await f_plain.fetch("https://example.com/big")
        assert r_plain.success is False
        assert r_plain.error_kind == NetworkErrorKind.RESPONSE_TOO_LARGE

        f_gz = SafeFetcher(max_response_bytes=1024, transport=httpx.MockTransport(gzip_handler))
        r_gz = await f_gz.fetch("https://example.com/bomb")
        assert r_gz.success is False
        assert r_gz.error_kind == NetworkErrorKind.RESPONSE_TOO_LARGE


@pytest.mark.asyncio
async def test_network_error_classifications_and_unsupported_mime() -> None:
    """DNS, TLS, connect/read timeouts, and binary MIME types are classified accurately."""
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", new=AsyncMock(side_effect=socket.gaierror("fail"))):
        f_dns = SafeFetcher()
        r_dns = await f_dns.fetch("https://missing.example.com/")
    assert r_dns.error_kind == NetworkErrorKind.DNS_ERROR

    def raise_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timeout")

    def raise_read(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timeout")

    def raise_tls(req: httpx.Request) -> httpx.Response:
        raise ssl.SSLCertVerificationError("cert mismatch")

    def pdf_resp(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"%PDF-1.4")

    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
        assert (
            await SafeFetcher(transport=httpx.MockTransport(raise_connect)).fetch(
                "https://example.com/"
            )
        ).error_kind == NetworkErrorKind.CONNECT_TIMEOUT
        assert (
            await SafeFetcher(transport=httpx.MockTransport(raise_read)).fetch(
                "https://example.com/"
            )
        ).error_kind == NetworkErrorKind.READ_TIMEOUT
        assert (
            await SafeFetcher(transport=httpx.MockTransport(raise_tls)).fetch(
                "https://example.com/"
            )
        ).error_kind == NetworkErrorKind.TLS_ERROR
        assert (
            await SafeFetcher(transport=httpx.MockTransport(pdf_resp)).fetch(
                "https://example.com/doc.pdf"
            )
        ).error_kind == NetworkErrorKind.UNSUPPORTED_MEDIA_TYPE
