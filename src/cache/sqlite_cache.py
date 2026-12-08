"""Asynchronous SQLite WAL cache with tiered TTLs, disk-cap eviction, and safe checkpointing."""

import asyncio
import contextlib
import hashlib
import os
import time
from pathlib import Path

import aiosqlite

from src.core.models import ExtractedDocument, SearchCategory, SearchResponse
from src.monitoring.logging import get_logger

logger = get_logger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS search_cache (
    cache_key TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    byte_size INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_expires ON search_cache (expires_at);
CREATE INDEX IF NOT EXISTS idx_search_lru ON search_cache (last_accessed_at);

CREATE TABLE IF NOT EXISTS document_cache (
    canonical_url TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    doc_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    byte_size INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_doc_expires ON document_cache (expires_at);
CREATE INDEX IF NOT EXISTS idx_doc_lru ON document_cache (last_accessed_at);
"""


def make_search_cache_key(
    normalized_query: str,
    mode: str,
    category: str,
    page: int,
    page_size: int,
    max_tokens: int,
    max_chars: int,
) -> str:
    """Build deterministic cache key for a search query + budget/page parameters."""
    raw = (
        f"{normalized_query.lower()}|{mode}|{category}|"
        f"p={page}|ps={page_size}|mt={max_tokens}|mc={max_chars}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SQLiteCache:
    """Single-writer async SQLite WAL cache with category TTLs and combined WAL/SHM disk cap."""

    def __init__(
        self,
        db_path: str = "/srv/data/llm-search/cache.db",
        max_mb: int = 512,
        ttl_news_s: int = 900,
        ttl_web_s: int = 21600,
        ttl_docs_s: int = 86400,
        cleanup_interval_s: int = 600,
        busy_timeout_ms: int = 5000,
        read_only: bool = False,
    ) -> None:
        self.db_path = db_path
        self.max_bytes = max(1, max_mb) * 1024 * 1024
        self.ttl_news_s = ttl_news_s
        self.ttl_web_s = ttl_web_s
        self.ttl_docs_s = ttl_docs_s
        self.cleanup_interval_s = cleanup_interval_s
        self.busy_timeout_ms = busy_timeout_ms
        self.read_only = read_only

        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._cleanup_task: asyncio.Task[None] | None = None

    def ttl_for_category(self, category: SearchCategory) -> int:
        """Return configured TTL in seconds for the given SearchCategory."""
        if category == SearchCategory.NEWS:
            return self.ttl_news_s
        if category in {SearchCategory.ACADEMIC, SearchCategory.CODE}:
            return self.ttl_docs_s
        return self.ttl_web_s

    async def initialize(self) -> None:
        """Open SQLite connection, enable WAL + busy_timeout, and create schema."""
        if self._conn is not None:
            return

        if not self.read_only:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(self.db_path)
            await self._conn.execute("PRAGMA journal_mode=WAL;")
            await self._conn.execute("PRAGMA synchronous=NORMAL;")
            await self._conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)};")
            await self._conn.executescript(_SCHEMA_SQL)
            await self._conn.commit()
        else:
            uri = f"file:{self.db_path}?mode=ro"
            self._conn = await aiosqlite.connect(uri, uri=True)
            await self._conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)};")

    async def close(self) -> None:
        """Cancel background cleanup task and close SQLite connection cleanly."""
        if self._cleanup_task is not None and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._cleanup_task
        self._cleanup_task = None

        if self._conn is not None:
            if not self.read_only:
                with contextlib.suppress(Exception):
                    await self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            await self._conn.close()
            self._conn = None

    def start_cleanup_loop(self) -> None:
        """Start periodic background cleanup and disk-cap enforcement."""
        if self.read_only or self._cleanup_task is not None:
            return
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(self.cleanup_interval_s)
            try:
                await self.cleanup_expired()
                await self.enforce_disk_limit()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("cache_cleanup_failed", error=str(exc))

    def total_disk_bytes(self) -> int:
        """Return combined byte size of main DB, WAL, and SHM files."""
        total = 0
        for suffix in ("", "-wal", "-shm"):
            path = f"{self.db_path}{suffix}"
            try:
                total += os.path.getsize(path)
            except OSError:
                continue
        return total

    async def get_document(self, canonical_url: str) -> ExtractedDocument | None:
        """Fetch a cached ExtractedDocument by canonical URL if unexpired."""
        if self._conn is None:
            return None
        now = time.time()
        try:
            async with self._conn.execute(
                "SELECT doc_json, expires_at FROM document_cache WHERE canonical_url = ?",
                (canonical_url,),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                logger.debug("cache_miss", kind="document", key=canonical_url)
                return None

            doc_json, expires_at = row
            if float(expires_at) <= now:
                logger.debug("cache_miss_expired", kind="document", key=canonical_url)
                if not self.read_only:
                    await self.invalidate_document(canonical_url)
                return None

            if not self.read_only:
                async with self._write_lock:
                    await self._conn.execute(
                        "UPDATE document_cache SET last_accessed_at = ? WHERE canonical_url = ?",
                        (now, canonical_url),
                    )
                    await self._conn.commit()

            logger.debug("cache_hit", kind="document", key=canonical_url)
            return ExtractedDocument.model_validate_json(doc_json)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_get_document_error", key=canonical_url, error=str(exc))
            return None

    async def set_document(
        self,
        doc: ExtractedDocument,
        category: SearchCategory = SearchCategory.GENERAL,
        ttl_s: int | None = None,
    ) -> None:
        """Store an ExtractedDocument keyed by canonical_url."""
        if self._conn is None or self.read_only:
            return
        now = time.time()
        ttl = ttl_s if ttl_s is not None else self.ttl_for_category(category)
        doc_json = doc.model_dump_json()
        byte_size = len(doc_json.encode("utf-8"))

        async with self._write_lock:
            try:
                await self._conn.execute(
                    """
                    INSERT INTO document_cache
                        (canonical_url, category, doc_json, created_at,
                         expires_at, last_accessed_at, byte_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(canonical_url) DO UPDATE SET
                        category = excluded.category,
                        doc_json = excluded.doc_json,
                        created_at = excluded.created_at,
                        expires_at = excluded.expires_at,
                        last_accessed_at = excluded.last_accessed_at,
                        byte_size = excluded.byte_size
                    """,
                    (
                        doc.canonical_url,
                        category.value,
                        doc_json,
                        now,
                        now + ttl,
                        now,
                        byte_size,
                    ),
                )
                await self._conn.commit()
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await self._conn.rollback()
                raise
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    await self._conn.rollback()
                logger.warning("cache_set_document_error", key=doc.canonical_url, error=str(exc))

    async def get_search(self, cache_key: str) -> SearchResponse | None:
        """Fetch a cached SearchResponse if present and unexpired."""
        if self._conn is None:
            return None
        now = time.time()
        try:
            async with self._conn.execute(
                "SELECT payload_json, expires_at FROM search_cache WHERE cache_key = ?",
                (cache_key,),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                logger.debug("cache_miss", kind="search", key=cache_key)
                return None

            payload_json, expires_at = row
            if float(expires_at) <= now:
                logger.debug("cache_miss_expired", kind="search", key=cache_key)
                if not self.read_only:
                    await self.invalidate_search(cache_key)
                return None

            if not self.read_only:
                async with self._write_lock:
                    await self._conn.execute(
                        "UPDATE search_cache SET last_accessed_at = ? WHERE cache_key = ?",
                        (now, cache_key),
                    )
                    await self._conn.commit()

            logger.debug("cache_hit", kind="search", key=cache_key)
            return SearchResponse.model_validate_json(payload_json)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_get_search_error", key=cache_key, error=str(exc))
            return None

    async def set_search(
        self,
        cache_key: str,
        response: SearchResponse,
        category: SearchCategory,
        ttl_s: int | None = None,
    ) -> None:
        """Store a SearchResponse with category-tiered TTL."""
        if self._conn is None or self.read_only:
            return
        now = time.time()
        ttl = ttl_s if ttl_s is not None else self.ttl_for_category(category)
        payload_json = response.model_dump_json()
        byte_size = len(payload_json.encode("utf-8"))

        async with self._write_lock:
            try:
                await self._conn.execute(
                    """
                    INSERT INTO search_cache
                        (cache_key, category, payload_json, created_at,
                         expires_at, last_accessed_at, byte_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        category = excluded.category,
                        payload_json = excluded.payload_json,
                        created_at = excluded.created_at,
                        expires_at = excluded.expires_at,
                        last_accessed_at = excluded.last_accessed_at,
                        byte_size = excluded.byte_size
                    """,
                    (cache_key, category.value, payload_json, now, now + ttl, now, byte_size),
                )
                await self._conn.commit()
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await self._conn.rollback()
                raise
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    await self._conn.rollback()
                logger.warning("cache_set_search_error", key=cache_key, error=str(exc))

    async def invalidate_document(self, canonical_url: str) -> None:
        """Remove a specific document from cache."""
        if self._conn is None or self.read_only:
            return
        async with self._write_lock:
            await self._conn.execute(
                "DELETE FROM document_cache WHERE canonical_url = ?",
                (canonical_url,),
            )
            await self._conn.commit()

    async def invalidate_search(self, cache_key: str) -> None:
        """Remove a specific search response from cache."""
        if self._conn is None or self.read_only:
            return
        async with self._write_lock:
            await self._conn.execute(
                "DELETE FROM search_cache WHERE cache_key = ?",
                (cache_key,),
            )
            await self._conn.commit()

    async def cleanup_expired(self, batch_size: int = 100) -> int:
        """Delete expired rows in small batches to avoid blocking active requests."""
        if self._conn is None or self.read_only:
            return 0
        now = time.time()
        deleted = 0
        async with self._write_lock:
            for table, pk in (("search_cache", "cache_key"), ("document_cache", "canonical_url")):
                while True:
                    cur = await self._conn.execute(
                        f"DELETE FROM {table} WHERE {pk} IN "  # noqa: S608
                        f"(SELECT {pk} FROM {table} WHERE expires_at <= ? LIMIT ?)",
                        (now, batch_size),
                    )
                    count = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                    deleted += count
                    await self._conn.commit()
                    if count < batch_size:
                        break
        if deleted > 0:
            logger.info("cache_expired_cleaned", deleted_rows=deleted)
        return deleted

    async def checkpoint_wal(self) -> tuple[int, int, int]:
        """Run a non-blocking PASSIVE WAL checkpoint."""
        if self._conn is None or self.read_only:
            return (0, 0, 0)
        async with self._write_lock:
            async with self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);") as cur:
                row = await cur.fetchone()
        if row and len(row) >= 3:
            return (int(row[0]), int(row[1]), int(row[2]))
        return (0, 0, 0)

    async def enforce_disk_limit(self, batch_size: int = 50) -> int:
        """Evict LRU rows in small batches when DB + WAL + SHM exceeds max_bytes."""
        if self._conn is None or self.read_only:
            return 0

        if self.total_disk_bytes() <= self.max_bytes:
            return 0

        evicted = 0
        await self.cleanup_expired(batch_size=batch_size)
        if self.total_disk_bytes() <= self.max_bytes:
            await self.checkpoint_wal()
            return 0

        # Estimate target payload bytes to shed, then delete oldest accessed rows in batches.
        async with self._write_lock:
            for _ in range(20):
                if self.total_disk_bytes() <= self.max_bytes:
                    break
                cur1 = await self._conn.execute(
                    "DELETE FROM document_cache WHERE canonical_url IN "
                    "(SELECT canonical_url FROM document_cache "
                    "ORDER BY last_accessed_at ASC LIMIT ?)",
                    (batch_size,),
                )
                c1 = cur1.rowcount if cur1.rowcount and cur1.rowcount > 0 else 0
                cur2 = await self._conn.execute(
                    "DELETE FROM search_cache WHERE cache_key IN "
                    "(SELECT cache_key FROM search_cache ORDER BY last_accessed_at ASC LIMIT ?)",
                    (batch_size,),
                )
                c2 = cur2.rowcount if cur2.rowcount and cur2.rowcount > 0 else 0
                await self._conn.commit()
                evicted += c1 + c2
                if c1 == 0 and c2 == 0:
                    break
            await self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            await self._conn.commit()

        if evicted > 0:
            logger.info(
                "cache_lru_evicted",
                evicted_rows=evicted,
                disk_bytes=self.total_disk_bytes(),
                max_bytes=self.max_bytes,
            )
        return evicted
