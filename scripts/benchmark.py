"""Local controlled performance & concurrency benchmark for LLM Search.

Measures mocked/local ASGI latency (P50/P95/P99/avg), cold vs warm SQLite cache,
REST vs Streamable HTTP MCP, and concurrency levels (1, 3, 5, 10).
Note: Results reflect local development hardware with mocked upstream HTTP,
not live internet or Ubuntu Server production performance.
"""

import asyncio
import json
import os
import socket
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
from src.api.app import create_app
from src.cache.sqlite_cache import SQLiteCache
from src.config.settings import Settings
from src.core.engine import SearchEngine
from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.eval.metrics import percentile
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
from src.providers.base import BaseSearchProvider

_BENCH_HTML = (
    "<html><head><title>Benchmark Article</title></head><body><main>"
    "<h1>Benchmarking</h1>"
    + ("<p>Python asyncio, HTTPX pooling, SQLite WAL, and Trafilatura extraction.</p>" * 8)
    + "</main></body></html>"
)


class _BenchProvider(BaseSearchProvider):
    def __init__(self, name: str, delay_s: float = 0.01) -> None:
        self.name = name
        self.supported_categories = set(SearchCategory)
        self.delay_s = delay_s
        super().__init__(max_retries=0)

    async def _execute_search(
        self, query: str, category: SearchCategory, limit: int
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        await asyncio.sleep(self.delay_s)
        return [
            ProviderResult(
                title=f"Doc for {query}",
                url=f"https://example.com/{abs(hash(query)) % 1000}",
                snippet="Benchmark snippet.",
                source_provider=self.name,
            )
        ], None


async def _run_benchmark() -> dict:
    tracemalloc.start()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = Settings(
            _env_file=None,
            api_keys="bench-key",
            rate_limit_rpm=10000,
            cache_db_path=str(tmp_path / "bench.db"),
        )
        providers = {
            "searxng": _BenchProvider("searxng"),
            "wikipedia": _BenchProvider("wikipedia"),
            "github": _BenchProvider("github"),
            "stackexchange": _BenchProvider("stackexchange"),
            "crossref": _BenchProvider("crossref"),
            "arxiv": _BenchProvider("arxiv"),
        }

        def html_handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"Content-Type": "text/html"}, text=_BENCH_HTML)

        fetcher = SafeFetcher(transport=httpx.MockTransport(html_handler))
        extractor = ContentExtractor(max_workers=2)
        cache = SQLiteCache(db_path=str(tmp_path / "bench.db"))
        engine = SearchEngine(
            providers=providers, settings=cfg, fetcher=fetcher, extractor=extractor, cache=cache
        )
        app = create_app(settings=cfg, engine=engine)
        addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        loop = asyncio.get_running_loop()

        results: dict[str, dict] = {}
        try:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
                ) as client:
                    headers = {"X-API-Key": "bench-key"}
                    with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
                        # 1. Cold-cache quick & deep REST
                        for mode in ("quick", "deep"):
                            lats: list[float] = []
                            for i in range(15):
                                t0 = time.perf_counter()
                                r = await client.get(
                                    "/api/v1/search",
                                    params={"q": f"cold {mode} query {i}", "mode": mode},
                                    headers=headers,
                                )
                                assert r.status_code == 200
                                lats.append((time.perf_counter() - t0) * 1000)
                            results[f"rest_cold_{mode}"] = {
                                "p50_ms": percentile(lats, 50),
                                "p95_ms": percentile(lats, 95),
                                "p99_ms": percentile(lats, 99),
                                "avg_ms": round(sum(lats) / len(lats), 2),
                            }

                        # 2. Warm-cache REST
                        warm_lats: list[float] = []
                        for _ in range(20):
                            t0 = time.perf_counter()
                            r = await client.get(
                                "/api/v1/search",
                                params={"q": "cold quick query 0", "mode": "quick"},
                                headers=headers,
                            )
                            assert r.status_code == 200
                            warm_lats.append((time.perf_counter() - t0) * 1000)
                        results["rest_warm_cache"] = {
                            "p50_ms": percentile(warm_lats, 50),
                            "p95_ms": percentile(warm_lats, 95),
                            "avg_ms": round(sum(warm_lats) / len(warm_lats), 2),
                        }

                        # 3. /read extraction
                        read_lats: list[float] = []
                        for i in range(10):
                            t0 = time.perf_counter()
                            r = await client.get(
                                "/api/v1/read",
                                params={"url": f"https://example.com/read/{i}"},
                                headers=headers,
                            )
                            assert r.status_code == 200
                            read_lats.append((time.perf_counter() - t0) * 1000)
                        results["rest_read"] = {
                            "p50_ms": percentile(read_lats, 50),
                            "p95_ms": percentile(read_lats, 95),
                            "avg_ms": round(sum(read_lats) / len(read_lats), 2),
                        }

                        # 4. MCP Streamable HTTP
                        mcp_lats: list[float] = []
                        mcp_headers = {
                            **headers,
                            "Content-Type": "application/json",
                            "Accept": "application/json, text/event-stream",
                        }
                        for i in range(10):
                            t0 = time.perf_counter()
                            r = await client.post(
                                "/mcp/",
                                json={
                                    "jsonrpc": "2.0",
                                    "id": i + 1,
                                    "method": "tools/call",
                                    "params": {
                                        "name": "web_search",
                                        "arguments": {"query": f"mcp bench {i}"},
                                    },
                                },
                                headers=mcp_headers,
                            )
                            assert r.status_code == 200
                            mcp_lats.append((time.perf_counter() - t0) * 1000)
                        results["mcp_streamable_http"] = {
                            "p50_ms": percentile(mcp_lats, 50),
                            "p95_ms": percentile(mcp_lats, 95),
                            "avg_ms": round(sum(mcp_lats) / len(mcp_lats), 2),
                        }

                        # 5. Concurrency sweep (1, 3, 5, 10)
                        conc_stats: dict[str, dict] = {}
                        for conc in (1, 3, 5, 10):
                            t0 = time.perf_counter()
                            resps = await asyncio.gather(
                                *(
                                    client.get(
                                        "/api/v1/search",
                                        params={"q": f"conc {conc} item {j}"},
                                        headers=headers,
                                    )
                                    for j in range(conc)
                                )
                            )
                            wall_ms = round((time.perf_counter() - t0) * 1000, 2)
                            errors = sum(1 for r in resps if r.status_code != 200)
                            conc_stats[f"c{conc}"] = {
                                "wall_ms": wall_ms,
                                "errors": errors,
                            }
                        results["concurrency"] = conc_stats

            current_mem, peak_mem = tracemalloc.get_traced_memory()
            results["resources"] = {
                "pid": os.getpid(),
                "tracemalloc_current_mb": round(current_mem / (1024 * 1024), 2),
                "tracemalloc_peak_mb": round(peak_mem / (1024 * 1024), 2),
                "sqlite_disk_bytes": cache.total_disk_bytes(),
            }
        finally:
            await fetcher.close()
            extractor.shutdown()
            tracemalloc.stop()

    return results


if __name__ == "__main__":
    out = asyncio.run(_run_benchmark())
    print(json.dumps(out, indent=2))
