# LLM Search

A self-hosted, SSRF-safe, LLM-native web search and content extraction engine built with Python, FastAPI, SearXNG, and the Model Context Protocol (MCP).

Designed to run privately on lightweight hardware (tested against 2 vCPU / 8 GB RAM constraints) with **zero paid search APIs**, **no vector database**, and **no mandatory LLM or browser dependencies**.

---

## Architecture

```text
LLM / AI Agent
   ├──► REST API (/api/v1/*) ──┐
   ├──► MCP HTTP (/mcp/) ──────┼──► FastAPI ASGI (1 worker, Auth + Rate Limit)
   └──► MCP stdio (--mcp-stdio)┘          │
                                          ▼
                                    SearchEngine
      ┌───────────────────────────────────┴───────────────────────────────────┐
      ▼                                                                       ▼
 QueryPlanner ──► ProviderRouter ──► SearchAggregator (Async + Circuit Breakers)  SQLiteCache
                                          │                                (aiosqlite + WAL)
                                          ▼
                                  URL Deduplicator
                                          │
                                          ▼
                            SafeFetcher (DNS-Pinned + SSRF Guard)
                                          │
                                          ▼
                       ContentExtractor (2-Worker ThreadPool + Trafilatura)
                                          │
                                          ▼
                       Chunker ──► Code-Aware BM25 ──► TokenBudgetPacker
```

---

## Key Features

- **Multi-Provider Discovery & Failover:** Aggregates self-hosted **SearXNG** (JSON API) alongside **Wikipedia**, **GitHub** (optional `GITHUB_TOKEN`), **Crossref**, **arXiv** (`defusedxml`), and **Stack Exchange** with per-provider timeouts, exponential backoff + jitter, `Retry-After` respect, and single-probe `HALF_OPEN` circuit breakers.
- **Two Search Modes:**
  - `quick`: Single normalized query, bounded fetching (max 5 URLs).
  - `deep`: Deterministic 1–3 query variants, broader fetching (max 10 URLs).
- **SSRF & DNS-Rebinding Protection (`SafeFetcher`):** Resolves DNS once per hop, blocks loopback/private/link-local/multicast/reserved/IPv4-mapped-IPv6 and non-canonical IPv4 forms, pins the validated IP at the connection layer while preserving `Host` and TLS SNI (`verify=True`), manually validates up to 3 redirect hops, and enforces a 2 MB streaming byte cap (including decompressed bytes).
- **Clean Content Extraction:** Bounded 2-worker `ThreadPoolExecutor` sanitizes scripts, nav/footer boilerplate, cookie banners, and hidden DOM nodes before running **Trafilatura** (with BeautifulSoup fallback), preserving `untrusted_content: true` and snippet fallbacks.
- **Code-Aware BM25 & Token-Budget Packing:** Splits documents along headings/paragraphs, ranks passages with a dependency-free BM25 scorer that preserves `snake_case`, `camelCase`, dotted identifiers, and API routes, and packs chunks within conservative `max_tokens` and `max_chars` limits.
- **SQLite WAL Cache:** Single-writer async `aiosqlite` cache in `WAL` mode with category-tiered TTLs (15m news, 6h web, 24h academic/code), non-blocking `PASSIVE` checkpoints, and combined DB+WAL+SHM disk-cap LRU eviction.
- **REST API & MCP Server:** Shares one `SearchEngine` instance across `/api/v1/*` and `/mcp/` (Streamable HTTP, `mcp==2.3.0`), plus a `stdio` entrypoint (`--mcp-stdio`) that proxies to REST to avoid competing SQLite writers.

---

## Project Structure

```text
├── src/
│   ├── api/            # FastAPI app, X-API-Key/Bearer auth, rate limiter, /api/v1 routes
│   ├── cache/          # Async SQLite WAL cache with tiered TTLs & disk cap
│   ├── chunking/       # Heading- and paragraph-aware document chunker
│   ├── config/         # Pydantic Settings configuration
│   ├── core/           # SearchEngine, QueryPlanner, Router, Aggregator, Deduplicator, BM25 Ranker
│   ├── eval/           # Search quality evaluation dataset, IR metrics, runner
│   ├── extractors/     # Bounded-threadpool Trafilatura + BS4 content extractor
│   ├── fetcher/        # SSRF validator & DNS-pinned SafeFetcher
│   ├── mcp_server/     # Shared MCP tool service, Streamable HTTP & stdio server
│   ├── monitoring/     # Structlog logging, provider health/quotas, network diagnostics
│   └── providers/      # SearXNG, Wikipedia, GitHub, Crossref, arXiv, Stack Exchange adapters
├── deploy/             # SearXNG settings.yml & Caddyfile
├── docs/               # Private Ubuntu deployment, backup, & rollback guide
├── scripts/            # Evaluation, local benchmark, & Ubuntu preflight scripts
├── tests/              # Unit, security, local TLS pinning, & live smoke tests
├── Dockerfile
├── docker-compose.yml
├── main.py
└── pyproject.toml
```

---

## Quick Start (Local Development)

**Prerequisites:** Python `>=3.12`

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env
# For local Windows/macOS runs, set CACHE_DB_PATH=./data/cache.db in .env
python main.py --host 127.0.0.1 --port 8000
```

Test the API:
```bash
curl -s http://127.0.0.1:8000/api/v1/health
curl -s -H "X-API-Key: dev-local-key-change-me" \
  "http://127.0.0.1:8000/api/v1/search?q=python+httpx&mode=quick"
```

---

## Private Ubuntu Server Deployment (Docker Compose)

Docker Compose runs `searxng` (internal Docker network only, no host ports), `llm-search` (bound to `127.0.0.1:8000`), and an optional `caddy` private TLS proxy (`--profile proxy`) with persistent storage under `/srv/data/llm-search/`.

See the full step-by-step guide in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and the read-only preflight script [scripts/preflight_ubuntu.sh](scripts/preflight_ubuntu.sh).

---

## REST API Reference (`/api/v1`)

Authenticate with `X-API-Key: <key>` or `Authorization: Bearer <key>` (except `/health`).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/search` | General web search (`q`, `mode`, `max_tokens`, `max_chars`, `page`, `page_size`) |
| `GET` | `/api/v1/news` | News search (15-minute cache TTL) |
| `GET` | `/api/v1/code` | Technical & GitHub search |
| `GET` | `/api/v1/academic` | Academic search (Crossref, arXiv, Wikipedia) |
| `GET` | `/api/v1/read` | SSRF-safe single-URL fetch and Markdown extraction (`url`, `max_tokens`, `max_chars`) |
| `GET` | `/api/v1/health` | Lightweight liveness & local cache readiness (unauthenticated) |
| `GET` | `/api/v1/providers` | Sanitized provider health, circuit-breaker states, and API quotas |

---

## MCP Integration

Six read-only tools are exposed: `web_search`, `web_news`, `web_code_search`, `web_academic_search`, `web_read`, and `web_search_status`.

### Streamable HTTP (`/mcp/`)
```json
{
  "mcpServers": {
    "llm-search": {
      "url": "http://127.0.0.1:8000/mcp/",
      "headers": {
        "X-API-Key": "dev-local-key-change-me"
      }
    }
  }
}
```

### Local `stdio`
```json
{
  "mcpServers": {
    "llm-search": {
      "command": "python",
      "args": ["main.py", "--mcp-stdio"],
      "env": {
        "MCP_STDIO_REST_URL": "http://127.0.0.1:8000",
        "API_KEYS": "dev-local-key-change-me"
      }
    }
  }
}
```

---

## Testing & Quality Checks

```bash
# Linter
ruff check src tests main.py scripts

# Full offline unit, security, and local TLS integration suite
pytest -m "not live" -v

# Live upstream smoke tests (hits Wikipedia, GitHub, Crossref, arXiv, Stack Exchange)
pytest -m live -v

# Offline Search Quality Evaluation & Local Benchmark
python scripts/evaluate.py
python scripts/benchmark.py
```

---

## License

MIT
