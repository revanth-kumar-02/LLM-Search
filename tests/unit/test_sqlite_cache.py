"""Unit tests for SQLiteCache WAL mode, TTLs, concurrency, disk cap, and recovery."""

import asyncio
from pathlib import Path

import pytest
from src.cache.sqlite_cache import SQLiteCache, make_search_cache_key
from src.core.models import (
    ExtractedDocument,
    ExtractionStatus,
    SearchCategory,
    SearchMode,
    SearchResponse,
)


def _doc(url: str, body: str = "Extracted markdown body.") -> ExtractedDocument:
    return ExtractedDocument(
        url=url,
        final_url=url,
        canonical_url=url,
        domain="example.com",
        title="Doc",
        markdown_content=body,
        extraction_status=ExtractionStatus.EXTRACTED,
        source_provider="searxng",
    )


@pytest.mark.asyncio
async def test_sqlite_wal_mode_busy_timeout_and_category_ttls(tmp_path: Path) -> None:
    """Cache initializes in WAL mode, sets busy_timeout, and applies category TTLs."""
    db_file = tmp_path / "cache.db"
    cache = SQLiteCache(
        db_path=str(db_file),
        ttl_news_s=900,
        ttl_web_s=21600,
        ttl_docs_s=86400,
        busy_timeout_ms=5000,
    )
    await cache.initialize()
    try:
        assert cache._conn is not None
        async with cache._conn.execute("PRAGMA journal_mode;") as cur:
            mode = (await cur.fetchone())[0]
        assert str(mode).lower() == "wal"

        async with cache._conn.execute("PRAGMA busy_timeout;") as cur:
            timeout = (await cur.fetchone())[0]
        assert int(timeout) == 5000

        assert cache.ttl_for_category(SearchCategory.NEWS) == 900
        assert cache.ttl_for_category(SearchCategory.GENERAL) == 21600
        assert cache.ttl_for_category(SearchCategory.ACADEMIC) == 86400
        assert cache.ttl_for_category(SearchCategory.CODE) == 86400

        # Document hit, miss, and TTL expiration.
        assert await cache.get_document("https://example.com/missing") is None
        await cache.set_document(_doc("https://example.com/1"), ttl_s=60)
        hit = await cache.get_document("https://example.com/1")
        assert hit is not None
        assert hit.markdown_content == "Extracted markdown body."

        await cache.set_document(_doc("https://example.com/expired"), ttl_s=-1)
        assert await cache.get_document("https://example.com/expired") is None
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_sqlite_concurrent_reads_writes_and_search_cache(tmp_path: Path) -> None:
    """Concurrent writes/reads and search response caching complete without lock errors."""
    db_file = tmp_path / "cache.db"
    cache = SQLiteCache(db_path=str(db_file))
    await cache.initialize()
    try:
        await asyncio.gather(
            *(cache.set_document(_doc(f"https://example.com/{i}")) for i in range(15))
        )
        reads = await asyncio.gather(
            *(cache.get_document(f"https://example.com/{i}") for i in range(15))
        )
        assert all(r is not None for r in reads)

        key = make_search_cache_key("python", "quick", "general", 1, 5, 4000, 12000)
        resp = SearchResponse(
            request_id="r1",
            query="python",
            planned_queries=["python"],
            mode=SearchMode.QUICK,
            category=SearchCategory.GENERAL,
            total_results=0,
            page=1,
            page_size=5,
            token_estimate=0,
            char_count=0,
        )
        await cache.set_search(key, resp, SearchCategory.GENERAL)
        cached = await cache.get_search(key)
        assert cached is not None
        assert cached.query == "python"
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_sqlite_disk_cap_accounting_wal_shm_and_checkpoint(tmp_path: Path) -> None:
    """Disk-cap enforcement accounts for DB+WAL+SHM, checkpoints WAL, and evicts LRU."""
    db_file = tmp_path / "cache.db"
    cache = SQLiteCache(db_path=str(db_file), max_mb=1)
    await cache.initialize()
    try:
        # Force a tiny max_bytes threshold (4 KB) after writing > 20 KB of documents.
        for i in range(10):
            await cache.set_document(_doc(f"https://example.com/{i}", body="x" * 3000))

        assert cache.total_disk_bytes() > 4096
        cache.max_bytes = 4096
        evicted = await cache.enforce_disk_limit(batch_size=3)
        assert evicted > 0

        ckpt = await cache.checkpoint_wal()
        assert len(ckpt) == 3
    finally:
        await cache.close()
