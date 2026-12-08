"""Heading- and paragraph-aware document chunker with stable chunk IDs."""

import hashlib
import math
import re
from datetime import datetime

from pydantic import BaseModel, Field

from src.core.models import ExtractedDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class DocumentChunk(BaseModel):
    """A bounded chunk of extracted document content with full source attribution."""

    chunk_id: str
    index: int = Field(ge=0)
    content: str
    heading_context: str = ""
    url: str
    canonical_url: str
    title: str = ""
    source_provider: str = ""
    contributing_providers: list[str] = Field(default_factory=list)
    author: str | None = None
    published_at: datetime | None = None
    char_count: int = Field(ge=0)
    token_estimate: int = Field(ge=0)


def _make_chunk_id(canonical_url: str, index: int) -> str:
    digest = hashlib.sha256(f"{canonical_url}::{index}".encode()).hexdigest()
    return digest[:16]


def _split_blocks_preserving_code(text: str) -> list[tuple[str, bool]]:
    """Split text into (block, is_code_fence) tuples on blank lines, keeping code fences."""
    lines = text.splitlines()
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_fence = False

    def flush(is_code: bool) -> None:
        if buf:
            joined = "\n".join(buf).strip()
            if joined:
                blocks.append((joined, is_code))
            buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_fence:
                buf.append(line)
                flush(True)
                in_fence = False
            else:
                flush(False)
                in_fence = True
                buf.append(line)
            continue

        if in_fence:
            buf.append(line)
            continue

        if not stripped:
            flush(False)
        elif _HEADING_RE.match(stripped):
            flush(False)
            blocks.append((stripped, False))
        else:
            buf.append(line)

    flush(in_fence)
    return blocks


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a block exceeding max_chars along sentence, line, or word boundaries."""
    if len(block) <= max_chars:
        return [block]

    # Prefer sentence boundaries first for prose.
    sentences = _SENTENCE_SPLIT_RE.split(block)
    if len(sentences) > 1:
        parts: list[str] = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                if current:
                    parts.append(current)
                    current = ""
                parts.extend(_hard_split(sent, max_chars))
            elif not current:
                current = sent
            elif len(current) + 1 + len(sent) <= max_chars:
                current = f"{current} {sent}"
            else:
                parts.append(current)
                current = sent
        if current:
            parts.append(current)
        return parts

    return _hard_split(block, max_chars)


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Split text on newlines or spaces, falling back to exact max_chars slices."""
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind("\n", 0, max_chars + 1)
        if cut <= 0:
            cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        chunk = remaining[:cut].strip()
        if chunk:
            parts.append(chunk)
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


class Chunker:
    """Splits ExtractedDocuments into bounded, heading-aware DocumentChunks."""

    def __init__(
        self,
        max_chunk_chars: int = 1200,
        overlap_chars: int = 150,
        chars_per_token_estimate: float = 3.0,
    ) -> None:
        if max_chunk_chars < 50:
            raise ValueError("max_chunk_chars must be >= 50")
        if overlap_chars < 0 or overlap_chars >= max_chunk_chars:
            raise ValueError("overlap_chars must be in [0, max_chunk_chars)")
        if chars_per_token_estimate <= 0:
            raise ValueError("chars_per_token_estimate must be > 0")

        self.max_chunk_chars = max_chunk_chars
        self.overlap_chars = overlap_chars
        self.chars_per_token_estimate = chars_per_token_estimate

    def _estimate_tokens(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token_estimate) if text else 0

    def chunk_document(
        self,
        doc: ExtractedDocument,
        contributing_providers: list[str] | None = None,
    ) -> list[DocumentChunk]:
        """Split an ExtractedDocument into bounded DocumentChunks with stable IDs."""
        text = doc.markdown_content.strip()
        if not text:
            return []

        providers = contributing_providers or (
            [doc.source_provider] if doc.source_provider else []
        )

        raw_blocks = _split_blocks_preserving_code(text)
        heading_stack: list[tuple[int, str]] = []
        raw_chunks: list[tuple[str, str]] = []  # (content, heading_context)

        current_text = ""
        current_heading = ""

        def flush_current() -> None:
            nonlocal current_text
            if current_text.strip():
                raw_chunks.append((current_text.strip(), current_heading))
            current_text = ""

        for block, is_code in raw_blocks:
            heading_match = None if is_code else _HEADING_RE.match(block)
            if heading_match:
                level = len(heading_match.group(1))
                heading_title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_title))
                new_heading = " > ".join(h[1] for h in heading_stack)

                # Start a fresh chunk at major heading boundaries when current has body text.
                if current_text and len(current_text) + 2 + len(block) > self.max_chunk_chars:
                    flush_current()
                current_heading = new_heading
                if not current_text:
                    current_text = block
                elif len(current_text) + 2 + len(block) <= self.max_chunk_chars:
                    current_text = f"{current_text}\n\n{block}"
                else:
                    flush_current()
                    current_text = block
                continue

            sub_blocks = (
                [block]
                if len(block) <= self.max_chunk_chars
                else _split_oversized_block(block, self.max_chunk_chars)
            )
            for sub in sub_blocks:
                if not current_text:
                    current_text = sub
                elif len(current_text) + 2 + len(sub) <= self.max_chunk_chars:
                    current_text = f"{current_text}\n\n{sub}"
                else:
                    prev_text = current_text
                    flush_current()
                    if self.overlap_chars > 0 and not is_code:
                        overlap = self._tail_overlap(prev_text, self.overlap_chars)
                        if overlap and len(overlap) + 2 + len(sub) <= self.max_chunk_chars:
                            current_text = f"{overlap}\n\n{sub}"
                        else:
                            current_text = sub
                    else:
                        current_text = sub

        flush_current()

        return [
            DocumentChunk(
                chunk_id=_make_chunk_id(doc.canonical_url, idx),
                index=idx,
                content=content,
                heading_context=heading_ctx,
                url=doc.url,
                canonical_url=doc.canonical_url,
                title=doc.title,
                source_provider=doc.source_provider,
                contributing_providers=list(providers),
                author=doc.author,
                published_at=doc.published_at,
                char_count=len(content),
                token_estimate=self._estimate_tokens(content),
            )
            for idx, (content, heading_ctx) in enumerate(raw_chunks)
        ]

    @staticmethod
    def _tail_overlap(text: str, max_overlap: int) -> str:
        """Extract a clean word-bounded tail overlap up to max_overlap chars."""
        if len(text) <= max_overlap:
            return text
        tail = text[-max_overlap:]
        first_space = tail.find(" ")
        if 0 < first_space < len(tail) - 1:
            return tail[first_space + 1 :].strip()
        return tail.strip()
