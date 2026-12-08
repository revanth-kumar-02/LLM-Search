"""Search and URL-read REST endpoints under /api/v1."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from src.api.rate_limit import enforce_rate_limit
from src.core.engine import SearchEngine
from src.core.models import (
    ErrorResponse,
    ReadResponse,
    SearchCategory,
    SearchMode,
    SearchRequest,
    SearchResponse,
)

router = APIRouter(tags=["Search"])

_COMMON_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid request or blocked URL"},
    401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
    422: {"model": ErrorResponse, "description": "Validation error"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    500: {"model": ErrorResponse, "description": "Internal server error"},
}


def get_search_engine(request: Request) -> SearchEngine:
    """Dependency returning the shared SearchEngine from app state."""
    return request.app.state.engine


async def _run_search(
    request: Request,
    engine: SearchEngine,
    q: str,
    mode: SearchMode,
    category: SearchCategory,
    infer_category: bool,
    max_tokens: int | None,
    max_chars: int | None,
    page: int,
    page_size: int,
) -> SearchResponse:
    req_model = SearchRequest(
        query=q,
        mode=mode,
        category=category,
        max_tokens=max_tokens,
        max_chars=max_chars,
        page=page,
        page_size=page_size,
    )
    request_id = getattr(request.state, "request_id", None)
    return await engine.search(
        req_model,
        request_id=request_id,
        infer_category=infer_category,
    )


@router.get(
    "/search",
    response_model=SearchResponse,
    responses=_COMMON_ERROR_RESPONSES,
    summary="General web search",
    description="Execute LLM-ready web search with automatic intent detection.",
)
async def search_web(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=1000, description="Search query string")],
    mode: Annotated[
        SearchMode, Query(description="Search depth: quick or deep")
    ] = SearchMode.QUICK,
    max_tokens: int | None = Query(None, ge=1, le=32000, description="Max estimated token budget"),
    max_chars: int | None = Query(None, ge=1, le=128000, description="Max character budget"),
    page: int = Query(1, ge=1, le=50, description="1-based page number"),
    page_size: int = Query(5, ge=1, le=20, description="Results per page"),
    _key_id: str = Depends(enforce_rate_limit),
    engine: SearchEngine = Depends(get_search_engine),  # noqa: B008
) -> SearchResponse:
    return await _run_search(
        request,
        engine,
        q,
        mode,
        SearchCategory.GENERAL,
        True,
        max_tokens,
        max_chars,
        page,
        page_size,
    )


@router.get(
    "/news",
    response_model=SearchResponse,
    responses=_COMMON_ERROR_RESPONSES,
    summary="News search",
    description="Search recent news sources with short-TTL caching.",
)
async def search_news(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=1000, description="News query string")],
    mode: Annotated[
        SearchMode, Query(description="Search depth: quick or deep")
    ] = SearchMode.QUICK,
    max_tokens: int | None = Query(None, ge=1, le=32000),
    max_chars: int | None = Query(None, ge=1, le=128000),
    page: int = Query(1, ge=1, le=50),
    page_size: int = Query(5, ge=1, le=20),
    _key_id: str = Depends(enforce_rate_limit),
    engine: SearchEngine = Depends(get_search_engine),  # noqa: B008
) -> SearchResponse:
    return await _run_search(
        request, engine, q, mode, SearchCategory.NEWS, False, max_tokens, max_chars, page, page_size
    )


@router.get(
    "/code",
    response_model=SearchResponse,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Code & technical search",
    description="Search GitHub, Stack Exchange, and technical sources.",
)
async def search_code(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=1000, description="Technical/code query")],
    mode: Annotated[
        SearchMode, Query(description="Search depth: quick or deep")
    ] = SearchMode.QUICK,
    max_tokens: int | None = Query(None, ge=1, le=32000),
    max_chars: int | None = Query(None, ge=1, le=128000),
    page: int = Query(1, ge=1, le=50),
    page_size: int = Query(5, ge=1, le=20),
    _key_id: str = Depends(enforce_rate_limit),
    engine: SearchEngine = Depends(get_search_engine),  # noqa: B008
) -> SearchResponse:
    return await _run_search(
        request, engine, q, mode, SearchCategory.CODE, False, max_tokens, max_chars, page, page_size
    )


@router.get(
    "/academic",
    response_model=SearchResponse,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Academic search",
    description="Search Crossref, arXiv, and Wikipedia scholarly sources.",
)
async def search_academic(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=1000, description="Academic query string")],
    mode: Annotated[
        SearchMode, Query(description="Search depth: quick or deep")
    ] = SearchMode.QUICK,
    max_tokens: int | None = Query(None, ge=1, le=32000),
    max_chars: int | None = Query(None, ge=1, le=128000),
    page: int = Query(1, ge=1, le=50),
    page_size: int = Query(5, ge=1, le=20),
    _key_id: str = Depends(enforce_rate_limit),
    engine: SearchEngine = Depends(get_search_engine),  # noqa: B008
) -> SearchResponse:
    return await _run_search(
        request,
        engine,
        q,
        mode,
        SearchCategory.ACADEMIC,
        False,
        max_tokens,
        max_chars,
        page,
        page_size,
    )


@router.get(
    "/read",
    response_model=ReadResponse,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Read and extract URL",
    description="SSRF-safe fetch and Markdown extraction of a single HTTP(S) URL.",
)
async def read_url_endpoint(
    request: Request,
    url: str = Query(..., min_length=8, max_length=2048, description="HTTP(S) URL to extract"),
    max_tokens: int | None = Query(None, ge=1, le=32000),
    max_chars: int | None = Query(None, ge=1, le=128000),
    _key_id: str = Depends(enforce_rate_limit),
    engine: SearchEngine = Depends(get_search_engine),  # noqa: B008
) -> ReadResponse:
    request_id = getattr(request.state, "request_id", None)
    return await engine.read_url(
        url=url,
        max_tokens=max_tokens,
        max_chars=max_chars,
        request_id=request_id,
    )
