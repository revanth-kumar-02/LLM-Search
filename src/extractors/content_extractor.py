"""Bounded-threadpool webpage content extractor using Trafilatura and BeautifulSoup."""

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import trafilatura
from bs4 import BeautifulSoup, Comment

from src.core.deduplicator import canonicalize_url, extract_domain
from src.core.models import ExtractedDocument, ExtractionStatus
from src.monitoring.logging import get_logger

logger = get_logger(__name__)

_SUPPORTED_MIME_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})
_BOILERPLATE_TAGS = ("script", "style", "noscript", "iframe", "svg", "nav", "footer", "aside")
_HIDDEN_STYLE_RE = re.compile(
    r"(display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)|font-size\s*:\s*0(?:px|em|rem|%)?\s*(?:;|$))",
    re.IGNORECASE,
)
_COOKIE_ATTR_RE = re.compile(r"(cookie[-_]?banner|cookie[-_]?consent|gdpr[-_]?banner)", re.I)


def _decode_bytes(raw: bytes, charset: str | None) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if b"\x00" in raw[:4096]:
        raise ValueError("Binary payload detected (null bytes)")

    encodings = [charset] if charset else []
    encodings.extend(["utf-8", "latin-1"])
    for enc in encodings:
        if not enc:
            continue
        try:
            return raw.decode(enc), warnings
        except (LookupError, UnicodeDecodeError):
            warnings.append(f"decode_fallback_from:{enc}")
    return raw.decode("utf-8", errors="replace"), warnings


def _parse_pub_date(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _sanitize_html(html_text: str) -> tuple[str, dict[str, str | None]]:
    """Strip scripts, boilerplate, hidden DOM nodes, and extract fallback metadata."""
    soup = BeautifulSoup(html_text, "lxml")

    # Extract basic HTML metadata before stripping tags.
    title_text = soup.title.get_text(" ", strip=True) if soup.title else ""
    canon_tag = soup.find("link", rel=lambda r: r and "canonical" in r)
    canonical_href = canon_tag.get("href") if canon_tag and canon_tag.get("href") else None

    desc_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    description = desc_tag.get("content") if desc_tag and desc_tag.get("content") else None

    author_tag = soup.find("meta", attrs={"name": re.compile(r"^author$", re.I)})
    author = author_tag.get("content") if author_tag and author_tag.get("content") else None

    html_tag = soup.find("html")
    language = html_tag.get("lang") if html_tag and html_tag.get("lang") else None

    # Remove HTML comments.
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    # Remove scripts, styles, nav, footer, aside, etc.
    for tag in soup.find_all(_BOILERPLATE_TAGS):
        tag.decompose()

    # Remove hidden DOM elements and obvious cookie banners.
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        if tag.has_attr("hidden") or str(tag.get("aria-hidden", "")).lower() == "true":
            tag.decompose()
            continue
        style = str(tag.get("style", ""))
        if style and _HIDDEN_STYLE_RE.search(style):
            tag.decompose()
            continue
        id_class = " ".join(
            [str(tag.get("id", "")), " ".join(tag.get("class", []) or [])]
        ).strip()
        if id_class and _COOKIE_ATTR_RE.search(id_class):
            tag.decompose()

    meta = {
        "title": title_text or None,
        "canonical_url": str(canonical_href) if canonical_href else None,
        "description": str(description) if description else None,
        "author": str(author) if author else None,
        "language": str(language) if language else None,
    }
    return str(soup), meta


class ContentExtractor:
    """Extracts clean Markdown and metadata in a bounded ThreadPoolExecutor."""

    def __init__(
        self,
        max_workers: int = 2,
        max_queued: int = 2,
        extraction_timeout_s: float = 3.0,
        min_content_chars: int = 50,
        max_input_chars: int = 1_500_000,
    ) -> None:
        self.max_workers = max(1, max_workers)
        self.max_queued = max(0, max_queued)
        self.extraction_timeout_s = max(0.1, extraction_timeout_s)
        self.min_content_chars = max(1, min_content_chars)
        self.max_input_chars = max(1000, max_input_chars)
        self._slot_sem = asyncio.Semaphore(self.max_workers + self.max_queued)
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="llm-search-extract",
        )

    def shutdown(self) -> None:
        """Shutdown the bounded extraction thread pool."""
        self._executor.shutdown(wait=False)

    def _extract_sync(
        self,
        raw_bytes: bytes,
        url: str,
        final_url: str,
        content_type: str | None,
        charset: str | None,
        source_provider: str,
        fallback_title: str,
    ) -> ExtractedDocument:
        domain = extract_domain(final_url)
        canonical_default = canonicalize_url(final_url)
        warnings: list[str] = []

        if content_type and content_type.lower() not in _SUPPORTED_MIME_TYPES:
            return ExtractedDocument(
                url=url,
                final_url=final_url,
                canonical_url=canonical_default,
                domain=domain,
                title=fallback_title,
                extraction_status=ExtractionStatus.FAILED,
                warnings=[f"unsupported_mime:{content_type}"],
                source_provider=source_provider,
                untrusted_content=True,
            )

        if not raw_bytes:
            return ExtractedDocument(
                url=url,
                final_url=final_url,
                canonical_url=canonical_default,
                domain=domain,
                title=fallback_title,
                extraction_status=ExtractionStatus.SNIPPET_FALLBACK,
                warnings=["empty_document"],
                source_provider=source_provider,
                untrusted_content=True,
            )

        try:
            text, decode_warnings = _decode_bytes(raw_bytes, charset)
            warnings.extend(decode_warnings)
        except ValueError as exc:
            return ExtractedDocument(
                url=url,
                final_url=final_url,
                canonical_url=canonical_default,
                domain=domain,
                title=fallback_title,
                extraction_status=ExtractionStatus.FAILED,
                warnings=[str(exc)],
                source_provider=source_provider,
                untrusted_content=True,
            )

        if len(text) > self.max_input_chars:
            warnings.append("input_truncated_to_max_chars")
            text = text[: self.max_input_chars]

        # Handle plain text directly without HTML parsing.
        if content_type == "text/plain":
            cleaned_text = text.strip()
            status = (
                ExtractionStatus.EXTRACTED
                if len(cleaned_text) >= self.min_content_chars
                else ExtractionStatus.SNIPPET_FALLBACK
            )
            if status != ExtractionStatus.EXTRACTED:
                warnings.append("short_document")
            return ExtractedDocument(
                url=url,
                final_url=final_url,
                canonical_url=canonical_default,
                domain=domain,
                title=fallback_title or final_url,
                markdown_content=cleaned_text,
                extraction_status=status,
                warnings=warnings,
                source_provider=source_provider,
                untrusted_content=True,
            )

        # HTML / XHTML path: sanitize DOM first, then run Trafilatura with BS4 fallback.
        sanitized_html, bs_meta = _sanitize_html(text)

        trafilatura_md = trafilatura.extract(
            sanitized_html,
            url=final_url,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_comments=False,
        )
        traf_meta = trafilatura.extract_metadata(sanitized_html, default_url=final_url)

        markdown_content = (trafilatura_md or "").strip()
        if len(markdown_content) < self.min_content_chars:
            # Controlled BeautifulSoup fallback on sanitized HTML.
            soup_clean = BeautifulSoup(sanitized_html, "lxml")
            main_node = soup_clean.find("main") or soup_clean.find("article") or soup_clean.body
            bs_text = (main_node or soup_clean).get_text("\n", strip=True)
            if len(bs_text) > len(markdown_content):
                markdown_content = bs_text
                warnings.append("used_bs4_fallback")

        if not markdown_content:
            warnings.append("empty_extraction")
            status = ExtractionStatus.SNIPPET_FALLBACK
        elif len(markdown_content) < self.min_content_chars:
            warnings.append("short_document")
            status = ExtractionStatus.SNIPPET_FALLBACK
        else:
            status = ExtractionStatus.EXTRACTED

        title = (
            (traf_meta.title if traf_meta and traf_meta.title else None)
            or bs_meta["title"]
            or fallback_title
            or final_url
        )
        canon_candidate = (
            (traf_meta.url if traf_meta and traf_meta.url else None)
            or bs_meta["canonical_url"]
            or final_url
        )
        try:
            canonical_url = canonicalize_url(canon_candidate)
        except Exception:  # noqa: BLE001
            canonical_url = canonical_default

        author = (
            (traf_meta.author if traf_meta and traf_meta.author else None)
            or bs_meta["author"]
        )
        description = (
            (traf_meta.description if traf_meta and traf_meta.description else None)
            or bs_meta["description"]
        )
        language = (
            (traf_meta.language if traf_meta and traf_meta.language else None)
            or bs_meta["language"]
        )
        published_at = _parse_pub_date(traf_meta.date if traf_meta else None)

        return ExtractedDocument(
            url=url,
            final_url=final_url,
            canonical_url=canonical_url,
            domain=domain,
            title=title.strip(),
            markdown_content=markdown_content,
            description=description,
            language=language,
            author=author,
            published_at=published_at,
            extraction_status=status,
            warnings=warnings,
            source_provider=source_provider,
            untrusted_content=True,
        )

    async def extract(
        self,
        raw_bytes: bytes,
        url: str,
        final_url: str | None = None,
        content_type: str | None = "text/html",
        charset: str | None = None,
        source_provider: str = "",
        fallback_title: str = "",
    ) -> ExtractedDocument:
        """Extract document asynchronously with bounded queue capacity and timeout."""
        target_final = final_url or url
        try:
            await asyncio.wait_for(self._slot_sem.acquire(), timeout=0.05)
        except TimeoutError:
            logger.warning("content_extraction_queue_full", url=target_final)
            return ExtractedDocument(
                url=url,
                final_url=target_final,
                canonical_url=canonicalize_url(target_final),
                domain=extract_domain(target_final),
                title=fallback_title or target_final,
                extraction_status=ExtractionStatus.SNIPPET_FALLBACK,
                warnings=["extraction_queue_full"],
                source_provider=source_provider,
                untrusted_content=True,
            )

        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            self._executor,
            self._extract_sync,
            raw_bytes,
            url,
            target_final,
            content_type,
            charset,
            source_provider,
            fallback_title,
        )
        # Hold the semaphore slot until the underlying worker thread actually exits,
        # preventing timed-out or cancelled awaits from piling up queued jobs.
        future.add_done_callback(lambda _fut: self._slot_sem.release())

        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=self.extraction_timeout_s)
        except TimeoutError:
            logger.warning("content_extraction_timeout", url=target_final)
            return ExtractedDocument(
                url=url,
                final_url=target_final,
                canonical_url=canonicalize_url(target_final),
                domain=extract_domain(target_final),
                title=fallback_title or target_final,
                extraction_status=ExtractionStatus.SNIPPET_FALLBACK,
                warnings=["extraction_timeout"],
                source_provider=source_provider,
                untrusted_content=True,
            )
