"""Unit tests for Chunker heading context, code fences, bounds, and stable IDs."""

from src.chunking.chunker import Chunker
from src.core.models import ExtractedDocument, ExtractionStatus


def _make_doc(markdown: str, url: str = "https://docs.example.com/guide") -> ExtractedDocument:
    return ExtractedDocument(
        url=url,
        final_url=url,
        canonical_url=url,
        domain="docs.example.com",
        title="Guide",
        markdown_content=markdown,
        author="Ada",
        extraction_status=ExtractionStatus.EXTRACTED,
        source_provider="searxng",
    )


def test_chunker_empty_and_short_documents() -> None:
    """Empty docs produce no chunks; short docs produce 1 bounded chunk with metadata."""
    chunker = Chunker(max_chunk_chars=300, overlap_chars=50)
    assert chunker.chunk_document(_make_doc("   \n  ")) == []

    short = chunker.chunk_document(_make_doc("Short paragraph about httpx."), ["searxng", "github"])
    assert len(short) == 1
    assert short[0].index == 0
    assert short[0].char_count <= 300
    assert short[0].contributing_providers == ["searxng", "github"]
    assert short[0].author == "Ada"


def test_chunker_preserves_headings_and_stable_ids() -> None:
    """Chunks track heading hierarchy and generate deterministic chunk_ids."""
    md = (
        "# Architecture\n\n"
        + ("Asyncio event loop details. " * 12)
        + "\n\n## Circuit Breaker\n\n"
        + ("Half-open probe prevents retry storms. " * 12)
    )
    chunker = Chunker(max_chunk_chars=250, overlap_chars=40)
    chunks1 = chunker.chunk_document(_make_doc(md))
    chunks2 = chunker.chunk_document(_make_doc(md))

    assert len(chunks1) >= 3
    assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]
    assert all(c.char_count <= 250 for c in chunks1)
    assert any("Architecture > Circuit Breaker" in c.heading_context for c in chunks1)


def test_chunker_handles_code_fences_without_exceeding_bounds() -> None:
    """Code blocks stay intact when small and split cleanly if larger than max_chunk_chars."""
    md = (
        "# API Usage\n\n"
        "```python\n"
        "async def fetch_data(client):\n"
        "    return await client.get('https://example.com')\n"
        "```\n\n"
        "Explanation paragraph."
    )
    chunker = Chunker(max_chunk_chars=300, overlap_chars=30)
    chunks = chunker.chunk_document(_make_doc(md))
    assert len(chunks) >= 1
    assert all(c.char_count <= 300 for c in chunks)
    assert any("async def fetch_data" in c.content for c in chunks)
