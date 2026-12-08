"""Unit tests for core Pydantic v2 models."""

import pytest
from pydantic import ValidationError
from src.core.models import (
    ErrorDetail,
    ErrorResponse,
    ExtractionStatus,
    RankedChunk,
    SearchCategory,
    SearchMode,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)


def test_search_request_strips_and_validates() -> None:
    """SearchRequest strips whitespace and rejects blank queries."""
    req = SearchRequest(query="  python httpx  ", mode=SearchMode.DEEP, max_tokens=2000)
    assert req.query == "python httpx"
    assert req.mode == SearchMode.DEEP
    assert req.category == SearchCategory.GENERAL

    with pytest.raises(ValidationError):
        SearchRequest(query="   ")


def test_search_response_defaults_and_untrusted_flag() -> None:
    """SearchResultItem marks content untrusted by default and serializes cleanly."""
    item = SearchResultItem(
        title="Example",
        url="https://example.com",
        canonical_url="https://example.com",
        domain="example.com",
        source_provider="searxng",
        extraction_status=ExtractionStatus.EXTRACTED,
        chunks=[RankedChunk(index=0, content="hello", token_estimate=2, char_count=5, score=1.0)],
    )
    assert item.untrusted_content is True

    resp = SearchResponse(
        request_id="req-1",
        query="example",
        planned_queries=["example"],
        mode=SearchMode.QUICK,
        category=SearchCategory.GENERAL,
        total_results=1,
        page=1,
        page_size=5,
        token_estimate=2,
        char_count=5,
        partial_failure=True,
        provider_warnings=["github: rate_limited"],
        results=[item],
    )
    data = resp.model_dump()
    assert data["partial_failure"] is True
    assert data["results"][0]["untrusted_content"] is True


def test_error_response_envelope() -> None:
    """ErrorResponse matches consistent API error contract."""
    err = ErrorResponse(
        error=ErrorDetail(
            code="RATE_LIMIT_EXCEEDED",
            message="Too many requests",
            request_id="req-123",
        )
    )
    assert err.model_dump()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
