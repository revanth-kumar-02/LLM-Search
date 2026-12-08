"""SSRF-safe, DNS-pinned asynchronous HTTPX fetcher with streaming size limits."""

import asyncio
import ipaddress
import socket
import ssl
from collections.abc import Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel

from src.core.models import NetworkErrorKind
from src.fetcher.ssrf import (
    SSRFError,
    ValidatedURL,
    format_pinned_netloc,
    validate_resolved_addresses,
    validate_url,
)
from src.monitoring.logging import get_logger
from src.providers.base import classify_exception

logger = get_logger(__name__)

_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_ALLOWED_MIME_PREFIXES = ("text/html", "application/xhtml+xml", "text/plain")


def _parse_content_type(header_val: str | None) -> tuple[str | None, str | None]:
    if not header_val:
        return None, None
    parts = [p.strip() for p in header_val.split(";")]
    mime = parts[0].lower() if parts and parts[0] else None
    charset = None
    for part in parts[1:]:
        if part.lower().startswith("charset="):
            charset = part.split("=", 1)[1].strip().strip('"').strip("'")
            break
    return mime, charset


def _is_supported_mime(mime: str | None) -> bool:
    if mime is None:
        return True
    return any(mime == prefix or mime.startswith(f"{prefix};") for prefix in _ALLOWED_MIME_PREFIXES)


def _sanitize_error_message(kind: NetworkErrorKind, raw_exc: Exception | str) -> str:
    """Return a public-safe error message without leaking internal IPs or host internals."""
    if kind == NetworkErrorKind.SSRF_BLOCKED:
        return "Blocked destination address or scheme"
    if kind == NetworkErrorKind.DNS_ERROR:
        return "DNS resolution failed"
    if kind == NetworkErrorKind.TLS_ERROR:
        return "TLS handshake or certificate verification failed"
    if kind == NetworkErrorKind.CONNECT_TIMEOUT:
        return "Connection timed out"
    if kind == NetworkErrorKind.READ_TIMEOUT:
        return "Read timed out"
    if kind == NetworkErrorKind.RESPONSE_TOO_LARGE:
        return "Response exceeded maximum allowed byte limit"
    if kind == NetworkErrorKind.UNSUPPORTED_MEDIA_TYPE:
        return "Unsupported content type"
    if kind == NetworkErrorKind.HTTP_STATUS:
        return str(raw_exc)
    return "Failed to fetch URL"


class SafeFetchResult(BaseModel):
    """Result of a SafeFetcher URL retrieval."""

    url: str
    final_url: str
    status_code: int | None = None
    content_type: str | None = None
    charset: str | None = None
    body: bytes = b""
    bytes_downloaded: int = 0
    redirect_count: int = 0
    pinned_ip: str | None = None
    success: bool = False
    error_kind: NetworkErrorKind | None = None
    error_message: str | None = None


class SafeFetcher:
    """Asynchronous HTTPX fetcher with DNS pinning, SSRF blocking, and streaming caps."""

    def __init__(
        self,
        connect_timeout_s: float = 1.5,
        read_timeout_s: float = 3.0,
        max_response_bytes: int = 2_097_152,
        max_redirects: int = 3,
        global_max_fetches: int = 5,
        http_pool_max_connections: int = 20,
        user_agent: str = (
            "LLMSearch/0.1 (https://localhost/llm-search; mailto:admin@localhost.local)"
        ),
        ssl_context: ssl.SSLContext | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        ip_validator: Callable[[list[tuple]], list[ipaddress.IPv4Address | ipaddress.IPv6Address]]
        | None = None,
        url_validator: Callable[[str], ValidatedURL] | None = None,
    ) -> None:
        self.connect_timeout_s = connect_timeout_s
        self.read_timeout_s = read_timeout_s
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self._semaphore = asyncio.Semaphore(max(1, global_max_fetches))
        self._ssl_context = ssl_context
        self._transport = transport
        self._ip_validator = ip_validator or validate_resolved_addresses
        self._url_validator = url_validator or validate_url
        self._limits = httpx.Limits(
            max_connections=max(1, http_pool_max_connections),
            max_keepalive_connections=min(10, max(1, http_pool_max_connections)),
        )
        self._timeout = httpx.Timeout(
            connect=connect_timeout_s,
            read=read_timeout_s,
            write=read_timeout_s,
            pool=read_timeout_s,
        )
        self._client: httpx.AsyncClient | None = None

    async def _resolve_and_pin(
        self,
        validated: ValidatedURL,
    ) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
        """Resolve DNS once and validate every returned IP address."""
        loop = asyncio.get_running_loop()
        infos = await asyncio.wait_for(
            loop.getaddrinfo(validated.hostname, validated.port, type=socket.SOCK_STREAM),
            timeout=self.connect_timeout_s,
        )
        valid_ips = self._ip_validator(infos)
        # Prefer IPv4 first when available, else first validated IPv6.
        for ip in valid_ips:
            if isinstance(ip, ipaddress.IPv4Address):
                return ip
        return valid_ips[0]

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is not None and not self._client.is_closed:
            return self._client
        verify: ssl.SSLContext | bool = (
            self._ssl_context if self._ssl_context is not None else True
        )
        if self._transport is not None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                timeout=self._timeout,
                limits=self._limits,
                follow_redirects=False,
            )
        else:
            self._client = httpx.AsyncClient(
                verify=verify,
                timeout=self._timeout,
                limits=self._limits,
                follow_redirects=False,
            )
        return self._client

    async def close(self) -> None:
        """Close the pooled HTTPX client cleanly."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def fetch(self, url: str) -> SafeFetchResult:
        """Validate, DNS-pin, follow validated redirects, and stream response safely."""
        async with self._semaphore:
            return await self._fetch_with_redirects(url)

    async def _fetch_with_redirects(self, start_url: str) -> SafeFetchResult:
        current_url = start_url
        redirect_count = 0
        last_pinned_ip: str | None = None
        client = self._get_client()

        while True:
                try:
                    validated = self._url_validator(current_url)
                except SSRFError as exc:
                    return SafeFetchResult(
                        url=start_url,
                        final_url=current_url,
                        redirect_count=redirect_count,
                        success=False,
                        error_kind=NetworkErrorKind.SSRF_BLOCKED,
                        error_message=_sanitize_error_message(NetworkErrorKind.SSRF_BLOCKED, exc),
                    )

                try:
                    pinned_ip = await self._resolve_and_pin(validated)
                    last_pinned_ip = str(pinned_ip)
                except SSRFError as exc:
                    logger.warning("ssrf_dns_blocked", url=current_url, reason=str(exc))
                    return SafeFetchResult(
                        url=start_url,
                        final_url=current_url,
                        redirect_count=redirect_count,
                        success=False,
                        error_kind=NetworkErrorKind.SSRF_BLOCKED,
                        error_message=_sanitize_error_message(NetworkErrorKind.SSRF_BLOCKED, exc),
                    )
                except Exception as exc:  # noqa: BLE001
                    kind = classify_exception(exc)
                    return SafeFetchResult(
                        url=start_url,
                        final_url=current_url,
                        redirect_count=redirect_count,
                        success=False,
                        error_kind=kind,
                        error_message=_sanitize_error_message(kind, exc),
                    )

                # Build connection URL using pinned IP while preserving Host and SNI.
                parsed = urlsplit(validated.url)
                pinned_netloc = format_pinned_netloc(pinned_ip, validated.port, validated.scheme)
                connect_url = urlunsplit(
                    (validated.scheme, pinned_netloc, parsed.path or "/", parsed.query, "")
                )

                headers = {
                    "Host": validated.host_header,
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
                    "Accept-Encoding": "gzip, deflate",
                }
                extensions: dict[str, object] = {}
                if validated.scheme == "https":
                    extensions["sni_hostname"] = validated.hostname

                try:
                    async with client.stream(
                        "GET",
                        connect_url,
                        headers=headers,
                        extensions=extensions,
                    ) as response:
                        if response.status_code in _REDIRECT_STATUS_CODES:
                            location = response.headers.get("Location")
                            if not location:
                                return SafeFetchResult(
                                    url=start_url,
                                    final_url=current_url,
                                    status_code=response.status_code,
                                    redirect_count=redirect_count,
                                    pinned_ip=last_pinned_ip,
                                    success=False,
                                    error_kind=NetworkErrorKind.HTTP_STATUS,
                                    error_message="Redirect missing Location header",
                                )
                            if redirect_count >= self.max_redirects:
                                return SafeFetchResult(
                                    url=start_url,
                                    final_url=current_url,
                                    status_code=response.status_code,
                                    redirect_count=redirect_count,
                                    pinned_ip=last_pinned_ip,
                                    success=False,
                                    error_kind=NetworkErrorKind.HTTP_STATUS,
                                    error_message="Maximum redirect limit exceeded",
                                )
                            current_url = urljoin(validated.url, location.strip())
                            redirect_count += 1
                            continue

                        if response.status_code >= 400:
                            return SafeFetchResult(
                                url=start_url,
                                final_url=validated.url,
                                status_code=response.status_code,
                                redirect_count=redirect_count,
                                pinned_ip=last_pinned_ip,
                                success=False,
                                error_kind=NetworkErrorKind.HTTP_STATUS,
                                error_message=f"HTTP {response.status_code}",
                            )

                        mime, charset = _parse_content_type(response.headers.get("Content-Type"))
                        if not _is_supported_mime(mime):
                            return SafeFetchResult(
                                url=start_url,
                                final_url=validated.url,
                                status_code=response.status_code,
                                content_type=mime,
                                charset=charset,
                                redirect_count=redirect_count,
                                pinned_ip=last_pinned_ip,
                                success=False,
                                error_kind=NetworkErrorKind.UNSUPPORTED_MEDIA_TYPE,
                                error_message=f"Unsupported content type: {mime}",
                            )

                        content_len_raw = response.headers.get("Content-Length")
                        if content_len_raw is not None:
                            try:
                                if int(content_len_raw) > self.max_response_bytes:
                                    return SafeFetchResult(
                                        url=start_url,
                                        final_url=validated.url,
                                        status_code=response.status_code,
                                        content_type=mime,
                                        charset=charset,
                                        redirect_count=redirect_count,
                                        pinned_ip=last_pinned_ip,
                                        success=False,
                                        error_kind=NetworkErrorKind.RESPONSE_TOO_LARGE,
                                        error_message=_sanitize_error_message(
                                            NetworkErrorKind.RESPONSE_TOO_LARGE, ""
                                        ),
                                    )
                            except ValueError:
                                pass

                        chunks: list[bytes] = []
                        decompressed_total = 0
                        async for chunk in response.aiter_bytes(chunk_size=16384):
                            decompressed_total += len(chunk)
                            if (
                                decompressed_total > self.max_response_bytes
                                or response.num_bytes_downloaded > self.max_response_bytes
                            ):
                                return SafeFetchResult(
                                    url=start_url,
                                    final_url=validated.url,
                                    status_code=response.status_code,
                                    content_type=mime,
                                    charset=charset,
                                    bytes_downloaded=decompressed_total,
                                    redirect_count=redirect_count,
                                    pinned_ip=last_pinned_ip,
                                    success=False,
                                    error_kind=NetworkErrorKind.RESPONSE_TOO_LARGE,
                                    error_message=_sanitize_error_message(
                                        NetworkErrorKind.RESPONSE_TOO_LARGE, ""
                                    ),
                                )
                            chunks.append(chunk)

                        body = b"".join(chunks)
                        return SafeFetchResult(
                            url=start_url,
                            final_url=validated.url,
                            status_code=response.status_code,
                            content_type=mime,
                            charset=charset,
                            body=body,
                            bytes_downloaded=len(body),
                            redirect_count=redirect_count,
                            pinned_ip=last_pinned_ip,
                            success=True,
                        )
                except Exception as exc:  # noqa: BLE001
                    kind = classify_exception(exc)
                    return SafeFetchResult(
                        url=start_url,
                        final_url=validated.url,
                        redirect_count=redirect_count,
                        pinned_ip=last_pinned_ip,
                        success=False,
                        error_kind=kind,
                        error_message=_sanitize_error_message(kind, exc),
                    )
