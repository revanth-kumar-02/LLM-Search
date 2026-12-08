"""Controlled local integration test verifying real socket IP pinning and TLS SNI."""

import asyncio
import datetime
import ipaddress
import socket
import ssl
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from src.core.models import NetworkErrorKind
from src.fetcher.safe_fetcher import SafeFetcher


def _generate_cert_pair(hostname: str, tmp_dir: Path) -> tuple[Path, Path]:
    """Generate a self-signed X.509 cert for `hostname` only (not 127.0.0.1)."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)])
    now = datetime.datetime.now(tz=datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(hostname)]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_dir / f"{hostname}.crt"
    key_path = tmp_dir / f"{hostname}.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


@pytest.mark.asyncio
async def test_real_socket_ip_pinning_and_tls_sni_verification() -> None:
    """Verify SafeFetcher connects to pinned 127.0.0.1 while verifying TLS for pinned.test."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cert_path, key_path = _generate_cert_pair("pinned.test", tmp_dir)

        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

        observed: dict[str, str] = {}

        async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            raw_req = await reader.read(4096)
            req_text = raw_req.decode("utf-8", errors="replace")
            for line in req_text.splitlines():
                if line.lower().startswith("host:"):
                    observed["host"] = line.split(":", 1)[1].strip()
            ssl_obj = writer.get_extra_info("ssl_object")
            if ssl_obj is not None:
                observed["peer"] = str(writer.get_extra_info("peername")[0])
            body = b"<html><body><p>Pinned TLS works</p></body></html>"
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/html; charset=utf-8\r\n"
                + f"Content-Length: {len(body)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + body
            )
            writer.write(resp)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handle_client, "127.0.0.1", 0, ssl=server_ctx)
        port = server.sockets[0].getsockname()[1]

        client_ctx = ssl.create_default_context(cafile=str(cert_path))
        addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        # Controlled test-only ip_validator allowing 127.0.0.1 for local socket test.
        def allow_local_for_test(_infos):
            return [ipaddress.ip_address("127.0.0.1")]

        try:
            fetcher = SafeFetcher(
                ssl_context=client_ctx,
                ip_validator=allow_local_for_test,
            )
            loop = asyncio.get_running_loop()
            with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
                ok_res = await fetcher.fetch(f"https://pinned.test:{port}/hello")

            assert ok_res.success is True
            assert ok_res.pinned_ip == "127.0.0.1"
            assert observed["peer"] == "127.0.0.1"
            assert observed["host"] == f"pinned.test:{port}"
            assert b"Pinned TLS works" in ok_res.body

            # Requesting a different hostname must FAIL TLS verification (never bypassed).
            with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
                bad_res = await fetcher.fetch(f"https://wrong.test:{port}/hello")
            assert bad_res.success is False
            assert bad_res.error_kind == NetworkErrorKind.TLS_ERROR
        finally:
            server.close()
            await server.wait_closed()
