"""Unit tests for NetworkDiagnostics classifying DNS, IPv4, IPv6, TLS, and timeouts."""

import asyncio
import socket
import ssl
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from src.core.models import NetworkErrorKind
from src.monitoring.diagnostics import NetworkDiagnostics


@pytest.mark.asyncio
async def test_diagnostics_dns_failure() -> None:
    """DNS resolution failure is classified as DNS_ERROR."""
    diag = NetworkDiagnostics(timeout_s=1.0)
    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", new=AsyncMock(side_effect=socket.gaierror("not found"))):
        report = await diag.diagnose_target("https://nonexistent.invalid")
    assert report.dns_ok is False
    assert report.error_kind == NetworkErrorKind.DNS_ERROR


@pytest.mark.asyncio
async def test_diagnostics_ipv4_and_ipv6_failures() -> None:
    """TCP failures independently classify IPv4 vs IPv6 errors."""
    diag = NetworkDiagnostics(timeout_s=1.0)
    with patch("asyncio.open_connection", side_effect=OSError("IPv4 refused")):
        ok4, _, kind4, _ = await diag.check_tcp("127.0.0.1", 1, socket.AF_INET)
    assert ok4 is False
    assert kind4 == NetworkErrorKind.IPV4_ERROR

    with patch("asyncio.open_connection", side_effect=OSError("IPv6 unreachable")):
        ok6, _, kind6, _ = await diag.check_tcp("::1", 443, socket.AF_INET6)
    assert ok6 is False
    assert kind6 == NetworkErrorKind.IPV6_ERROR


@pytest.mark.asyncio
async def test_diagnostics_tls_and_timeouts() -> None:
    """TLS errors, connect timeouts, and read timeouts are independently classified."""
    diag = NetworkDiagnostics(timeout_s=0.5)

    with patch("asyncio.open_connection", side_effect=ssl.SSLCertVerificationError("bad cert")):
        tls_ok, _, tls_kind, _ = await diag.check_tls("example.com", 443)
    assert tls_ok is False
    assert tls_kind == NetworkErrorKind.TLS_ERROR

    with respx.mock:
        respx.get("https://example.com/").mock(side_effect=httpx.ConnectTimeout("connect"))
        ok_c, _, kind_c, _ = await diag.check_http_read("https://example.com/")
    assert ok_c is False
    assert kind_c == NetworkErrorKind.CONNECT_TIMEOUT

    with respx.mock:
        respx.get("https://example.com/").mock(side_effect=httpx.ReadTimeout("read"))
        ok_r, _, kind_r, _ = await diag.check_http_read("https://example.com/")
    assert ok_r is False
    assert kind_r == NetworkErrorKind.READ_TIMEOUT


@pytest.mark.asyncio
async def test_diagnostics_full_happy_path() -> None:
    """Full diagnose_target succeeds when DNS, TCP, TLS, and HTTP read succeed."""
    diag = NetworkDiagnostics(timeout_s=1.0)
    fake_writer = AsyncMock()
    fake_writer.close = lambda: None
    fake_writer.wait_closed = AsyncMock()

    addrinfo = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (
            socket.AF_INET6,
            socket.SOCK_STREAM,
            6,
            "",
            ("2606:2800:220:1:248:1893:25c8:1946", 443, 0, 0),
        ),
    ]
    loop = asyncio.get_running_loop()
    with (
        patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addrinfo)),
        patch("asyncio.open_connection", return_value=(AsyncMock(), fake_writer)),
        respx.mock,
    ):
        respx.get("https://example.com/").mock(return_value=httpx.Response(200))
        report = await diag.diagnose_target("https://example.com/")

    assert report.dns_ok is True
    assert report.ipv4_ok is True
    assert report.ipv6_ok is True
    assert report.tls_ok is True
    assert report.http_ok is True
    assert report.error_kind is None
