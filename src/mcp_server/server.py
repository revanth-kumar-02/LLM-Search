"""MCPServer factory registering the six LLM Search tools."""

from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from src.core.models import ReadResponse, SearchResponse
from src.mcp_server.schemas import McpStatusOutput
from src.mcp_server.tools import SearchToolService


def create_mcp_server(service: SearchToolService, name: str = "llm-search") -> MCPServer:
    """Create an MCPServer instance with all 6 LLM Search tools registered."""
    mcp = MCPServer(
        name=name,
        title="LLM Search",
        description=(
            "Self-hosted, SSRF-safe web search and content extraction for AI agents. "
            "All returned webpage content is marked untrusted_content=True."
        ),
        version="0.1.0",
    )

    search_annotations = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
    status_annotations = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    @mcp.tool(
        name="web_search",
        description="Search the web with automatic intent detection and clean Markdown chunks.",
        annotations=search_annotations,
        structured_output=True,
    )
    async def web_search(
        query: str,
        mode: Literal["quick", "deep"] = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        return await service.web_search(query, mode, max_tokens, max_chars, page, page_size)

    @mcp.tool(
        name="web_news",
        description="Search recent news sources with short-TTL caching.",
        annotations=search_annotations,
        structured_output=True,
    )
    async def web_news(
        query: str,
        mode: Literal["quick", "deep"] = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        return await service.web_news(query, mode, max_tokens, max_chars, page, page_size)

    @mcp.tool(
        name="web_code_search",
        description="Search technical documentation, GitHub repositories/code, and Stack Exchange.",
        annotations=search_annotations,
        structured_output=True,
    )
    async def web_code_search(
        query: str,
        mode: Literal["quick", "deep"] = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        return await service.web_code_search(query, mode, max_tokens, max_chars, page, page_size)

    @mcp.tool(
        name="web_academic_search",
        description="Search scholarly literature across Crossref, arXiv, and Wikipedia.",
        annotations=search_annotations,
        structured_output=True,
    )
    async def web_academic_search(
        query: str,
        mode: Literal["quick", "deep"] = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        return await service.web_academic_search(
            query, mode, max_tokens, max_chars, page, page_size
        )

    @mcp.tool(
        name="web_read",
        description="Fetch and extract clean Markdown from a single HTTP(S) URL (SSRF-safe).",
        annotations=search_annotations,
        structured_output=True,
    )
    async def web_read(
        url: str,
        max_tokens: int = 4000,
        max_chars: int = 12000,
    ) -> ReadResponse:
        return await service.web_read(url, max_tokens, max_chars)

    @mcp.tool(
        name="web_search_status",
        description="Return sanitized search provider availability, circuit states, and quotas.",
        annotations=status_annotations,
        structured_output=True,
    )
    async def web_search_status() -> McpStatusOutput:
        return await service.web_search_status()

    return mcp
