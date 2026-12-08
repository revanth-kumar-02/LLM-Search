"""Independent network diagnostics for DNS, IPv4/IPv6, TLS, and HTTP timeouts."""

import asyncio
import socket
import ssl
import time
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from src.core.models import NetworkErrorKind
from src.providers.base import classify_exception


class DiagnosticCheckResult(BaseModel):
    """Structured diagnostic report for a target URL or host."""

    target: str
    host: str
    port: int
    dns_ok: bool = False
    ipv4_addresses: list[str] = Field(default_factory=list)
    ipv6_addresses: list[str] = Field(default_factory=list)
    ipv4_ok: bool | None = None
    ipv6_ok: bool | None = None
    tls_ok: bool | None = None
    http_ok: bool | None = None
    error_kind: NetworkErrorKind | None = None
    error_message: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)


class NetworkDiagnostics:
    """Runs isolated diagnostic probes for DNS, IPv4, IPv6, TLS, and HTTP read."""

    def __init__(
        self,
        timeout_s: float = 3.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self._client = client

    async def check_dns(
        self,
        host: str,
        port: int = 443,
    ) -> tuple[list[str], list[str], float, NetworkErrorKind | None, str | None]:
        """Resolve A (IPv4) and AAAA (IPv6) records for host."""
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        try:
            infos = await asyncio.wait_for(
                loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
                timeout=self.timeout_s,
            )
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            v4: list[str] = []
            v6: list[str] = []
            for family, _, _, _, sockaddr in infos:
                ip = str(sockaddr[0])
                if family == socket.AF_INET and ip not in v4:
                    v4.append(ip)
                elif family == socket.AF_INET6 and ip not in v6:
                    v6.append(ip)
            return v4, v6, elapsed, None, None
        except TimeoutError as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return [], [], elapsed, NetworkErrorKind.CONNECT_TIMEOUT, f"DNS timeout: {exc}"
        except socket.gaierror as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return [], [], elapsed, NetworkErrorKind.DNS_ERROR, str(exc)
        except OSError as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return [], [], elapsed, NetworkErrorKind.DNS_ERROR, str(exc)

    async def check_tcp(
        self,
        ip: str,
        port: int,
        family: socket.AddressFamily,
    ) -> tuple[bool, float, NetworkErrorKind | None, str | None]:
        """Test raw TCP reachability for a specific IPv4 or IPv6 address."""
        started = time.perf_counter()
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(ip, port, family=family),
                timeout=self.timeout_s,
            )
            writer.close()
            await writer.wait_closed()
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return True, elapsed, None, None
        except TimeoutError:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return False, elapsed, NetworkErrorKind.CONNECT_TIMEOUT, f"TCP timeout to {ip}:{port}"
        except OSError as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            kind = (
                NetworkErrorKind.IPV6_ERROR
                if family == socket.AF_INET6
                else NetworkErrorKind.IPV4_ERROR
            )
            return False, elapsed, kind, str(exc)

    async def check_tls(
        self,
        host: str,
        port: int = 443,
    ) -> tuple[bool, float, NetworkErrorKind | None, str | None]:
        """Test TLS handshake and certificate verification for host."""
        started = time.perf_counter()
        ssl_ctx = ssl.create_default_context()
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host),
                timeout=self.timeout_s,
            )
            writer.close()
            await writer.wait_closed()
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return True, elapsed, None, None
        except ssl.SSLError as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return False, elapsed, NetworkErrorKind.TLS_ERROR, str(exc)
        except TimeoutError:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return False, elapsed, NetworkErrorKind.CONNECT_TIMEOUT, f"TLS timeout to {host}:{port}"
        except OSError as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return False, elapsed, classify_exception(exc), str(exc)

    async def check_http_read(
        self,
        url: str,
    ) -> tuple[bool, float, NetworkErrorKind | None, str | None]:
        """Test HTTP request/read with explicit connect and read timeouts."""
        started = time.perf_counter()
        timeout = httpx.Timeout(
            connect=self.timeout_s,
            read=self.timeout_s,
            write=self.timeout_s,
            pool=self.timeout_s,
        )
        headers = {
            "User-Agent": (
                "LLMSearch/0.1 (https://localhost/llm-search; mailto:admin@localhost.local)"
            )
        }
        try:
            if self._client is not None:
                resp = await self._client.get(url, headers=headers, timeout=timeout)
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.get(url, headers=headers)
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            resp.raise_for_status()
            return True, elapsed, None, None
        except Exception as exc:  # noqa: BLE001
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return False, elapsed, classify_exception(exc), str(exc)

    async def diagnose_target(self, url: str) -> DiagnosticCheckResult:
        """Run full diagnostic suite (DNS, IPv4, IPv6, TLS, HTTP read) on a URL."""
        parsed = urlparse(url)
        host = parsed.hostname or url
        is_https = parsed.scheme == "https"
        port = parsed.port or (443 if is_https else 80)

        result = DiagnosticCheckResult(target=url, host=host, port=port)

        v4, v6, dns_ms, dns_err, dns_msg = await self.check_dns(host, port)
        result.timings_ms["dns"] = dns_ms
        result.ipv4_addresses = v4
        result.ipv6_addresses = v6
        result.dns_ok = dns_err is None and bool(v4 or v6)

        if not result.dns_ok:
            result.error_kind = dns_err or NetworkErrorKind.DNS_ERROR
            result.error_message = dns_msg or "No DNS records returned"
            return result

        if v4:
            v4_ok, v4_ms, v4_err, v4_msg = await self.check_tcp(v4[0], port, socket.AF_INET)
            result.ipv4_ok = v4_ok
            result.timings_ms["ipv4_tcp"] = v4_ms
            if not v4_ok and result.error_kind is None:
                result.error_kind = v4_err
                result.error_message = v4_msg

        if v6:
            v6_ok, v6_ms, v6_err, v6_msg = await self.check_tcp(v6[0], port, socket.AF_INET6)
            result.ipv6_ok = v6_ok
            result.timings_ms["ipv6_tcp"] = v6_ms
            if not v6_ok and result.error_kind is None and not result.ipv4_ok:
                result.error_kind = v6_err
                result.error_message = v6_msg

        if is_https:
            tls_ok, tls_ms, tls_err, tls_msg = await self.check_tls(host, port)
            result.tls_ok = tls_ok
            result.timings_ms["tls"] = tls_ms
            if not tls_ok:
                result.error_kind = tls_err
                result.error_message = tls_msg
                return result

        http_ok, http_ms, http_err, http_msg = await self.check_http_read(url)
        result.http_ok = http_ok
        result.timings_ms["http_read"] = http_ms
        if not http_ok:
            result.error_kind = http_err
            result.error_message = http_msg

        return result
