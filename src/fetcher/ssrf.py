"""SSRF validation for URLs, schemes, DNS results, and IPv4/IPv6 addresses."""

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

_PROHIBITED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
    }
)


class SSRFError(ValueError):
    """Raised when a URL, hostname, or resolved IP violates SSRF policy."""


@dataclass(frozen=True)
class ValidatedURL:
    """Parsed and validated HTTP(S) URL."""

    url: str
    scheme: str
    hostname: str
    port: int
    host_header: str


def validate_ip_address(ip_str: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Validate that an IP address is globally routable and not prohibited."""
    try:
        ip = ipaddress.ip_address(ip_str.strip())
    except ValueError as exc:
        raise SSRFError("Invalid IP address") from exc

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        _check_ip_obj(ip.ipv4_mapped)

    _check_ip_obj(ip)
    return ip


def _check_ip_obj(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise SSRFError("Destination IP address is not permitted")


def validate_url(url: str) -> ValidatedURL:
    """Validate URL scheme, hostname, port, and literal/alternative IP if present."""
    raw = url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch in {"\\", " ", "\t"} for ch in raw):
        raise SSRFError("URL contains prohibited control or whitespace characters")

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise SSRFError(f"Unsupported URL scheme: {scheme or 'empty'}")

    if parts.username or parts.password:
        raise SSRFError("Embedded URL credentials are not permitted")

    hostname = (parts.hostname or "").lower().rstrip(".")
    if not hostname:
        raise SSRFError("URL must include a hostname")

    if (
        hostname in _PROHIBITED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise SSRFError("Destination hostname is not permitted")

    port = parts.port or (443 if scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise SSRFError("Invalid URL port")

    # Reject standard IP literals in prohibited ranges AND alternative IPv4 forms
    # (decimal integer e.g. 2130706433, hex e.g. 0x7f000001, octal/short e.g. 127.1).
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        try:
            packed = socket.inet_aton(hostname)
        except OSError:
            pass
        else:
            canonical_v4 = socket.inet_ntoa(packed)
            validate_ip_address(canonical_v4)
            raise SSRFError("Non-canonical IPv4 host representation is not permitted") from None
    else:
        validate_ip_address(hostname)

    default_port = 443 if scheme == "https" else 80
    host_fmt = f"[{hostname}]" if ":" in hostname else hostname
    host_header = host_fmt if port == default_port else f"{host_fmt}:{port}"

    return ValidatedURL(
        url=raw,
        scheme=scheme,
        hostname=hostname,
        port=port,
        host_header=host_header,
    )


def validate_resolved_addresses(
    infos: list[tuple],
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Validate every address returned by getaddrinfo; fail closed on any bad IP."""
    if not infos:
        raise SSRFError("DNS resolution returned no addresses")

    validated: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0]).split("%")[0]
        ip_obj = validate_ip_address(ip_str)
        if str(ip_obj) not in seen:
            seen.add(str(ip_obj))
            validated.append(ip_obj)
    return validated


def format_pinned_netloc(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    port: int,
    scheme: str,
) -> str:
    """Format pinned IP + port as URL netloc for HTTPX connection."""
    default_port = 443 if scheme == "https" else 80
    host_part = f"[{ip}]" if isinstance(ip, ipaddress.IPv6Address) else str(ip)
    return host_part if port == default_port else f"{host_part}:{port}"


def is_ip_literal(hostname: str) -> bool:
    """Return True if hostname is an IPv4 or IPv6 literal."""
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def get_family_for_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> socket.AddressFamily:
    """Return socket.AF_INET or socket.AF_INET6 for an IP object."""
    return socket.AF_INET6 if isinstance(ip, ipaddress.IPv6Address) else socket.AF_INET
