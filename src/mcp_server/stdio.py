"""Local stdio MCP entrypoint routing through the shared REST service."""

import asyncio
import contextlib
import sys

import httpx

from src.config.settings import Settings, get_settings
from src.core.engine import SearchEngine
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
from src.mcp_server.server import create_mcp_server
from src.mcp_server.tools import EngineToolBackend, RestToolBackend, SearchToolService
from src.monitoring.health import ProviderHealthRegistry
from src.monitoring.logging import configure_logging, get_logger
from src.providers.arxiv import ArxivProvider
from src.providers.crossref import CrossrefProvider
from src.providers.github import GitHubProvider
from src.providers.searxng import SearXNGProvider
from src.providers.stackexchange import StackExchangeProvider
from src.providers.wikipedia import WikipediaProvider

logger = get_logger(__name__)


async def run_stdio_server(
    settings: Settings | None = None,
    standalone: bool = False,
) -> None:
    """Run the MCP stdio server with all logs routed exclusively to stderr."""
    cfg = settings or get_settings()
    configure_logging(log_level=cfg.log_level, json_logs=False, stream=sys.stderr)

    client: httpx.AsyncClient | None = None
    extractor: ContentExtractor | None = None

    try:
        if not standalone:
            api_key = cfg.parsed_api_keys[0] if cfg.parsed_api_keys else ""
            client = httpx.AsyncClient(timeout=35.0)
            backend = RestToolBackend(
                base_url=cfg.mcp_stdio_rest_url,
                api_key=api_key,
                client=client,
            )
            logger.info("mcp_stdio_started", mode="rest_proxy", target=cfg.mcp_stdio_rest_url)
        else:
            # Standalone mode runs without SQLite cache writes to prevent competing writers.
            registry = ProviderHealthRegistry()
            client = httpx.AsyncClient(timeout=cfg.provider_timeout_s)
            common = {
                "timeout_s": cfg.provider_timeout_s,
                "failure_threshold": cfg.cb_failure_threshold,
                "recovery_timeout_s": cfg.cb_recovery_timeout_s,
                "health_registry": registry,
                "client": client,
            }
            providers = {
                "searxng": SearXNGProvider(base_url=cfg.searxng_base_url, **common),
                "wikipedia": WikipediaProvider(**common),
                "github": GitHubProvider(github_token=cfg.github_token, **common),
                "crossref": CrossrefProvider(mailto=cfg.crossref_mailto, **common),
                "arxiv": ArxivProvider(**common),
                "stackexchange": StackExchangeProvider(api_key=cfg.stackexchange_key, **common),
            }
            fetcher = SafeFetcher(
                connect_timeout_s=cfg.fetch_connect_timeout_s,
                read_timeout_s=cfg.fetch_read_timeout_s,
                max_response_bytes=cfg.max_response_bytes,
                max_redirects=cfg.max_redirects,
                global_max_fetches=cfg.global_max_fetches,
                http_pool_max_connections=cfg.http_pool_max_connections,
            )
            extractor = ContentExtractor(max_workers=cfg.extraction_workers)
            engine = SearchEngine(
                providers=providers,
                settings=cfg,
                fetcher=fetcher,
                extractor=extractor,
                cache=None,
            )
            backend = EngineToolBackend(engine=engine, health_registry=registry)
            logger.info("mcp_stdio_started", mode="standalone_no_sqlite_writer")

        service = SearchToolService(backend)
        mcp_server = create_mcp_server(service)
        await mcp_server.run_stdio_async()
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("mcp_stdio_shutdown_requested")
    finally:
        if extractor is not None:
            extractor.shutdown()
        if client is not None:
            await client.aclose()
        logger.info("mcp_stdio_stopped")


def main_stdio(standalone: bool = False) -> None:
    """Synchronous wrapper for running the stdio MCP server."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_stdio_server(standalone=standalone))
