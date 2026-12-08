"""Core Pydantic v2 data models for LLM Search."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class SearchMode(StrEnum):
    """Search depth and latency profile."""

    QUICK = "quick"
    DEEP = "deep"


class SearchCategory(StrEnum):
    """Logical search domain/intent."""

    GENERAL = "general"
    NEWS = "news"
    CODE = "code"
    ACADEMIC = "academic"


class CircuitState(StrEnum):
    """Three-state circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class ExtractionStatus(StrEnum):
    """Outcome of webpage content extraction."""

    EXTRACTED = "extracted"
    SNIPPET_FALLBACK = "snippet_fallback"
    FAILED = "failed"


class NetworkErrorKind(StrEnum):
    """Classified network/provider failure categories for diagnostics."""

    DNS_ERROR = "dns_error"
    IPV4_ERROR = "ipv4_error"
    IPV6_ERROR = "ipv6_error"
    TLS_ERROR = "tls_error"
    CONNECT_TIMEOUT = "connect_timeout"
    READ_TIMEOUT = "read_timeout"
    HTTP_STATUS = "http_status"
    RATE_LIMITED = "rate_limited"
    CIRCUIT_OPEN = "circuit_open"
    SSRF_BLOCKED = "ssrf_blocked"
    RESPONSE_TOO_LARGE = "response_too_large"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    PARSE_ERROR = "parse_error"
    UNKNOWN = "unknown"


class SearchRequest(BaseModel):
    """Validated search request shared by REST and MCP layers."""

    query: str = Field(..., min_length=1, max_length=1000)
    mode: SearchMode = SearchMode.QUICK
    category: SearchCategory = SearchCategory.GENERAL
    max_tokens: int | None = Field(default=None, ge=1, le=32000)
    max_chars: int | None = Field(default=None, ge=1, le=128000)
    page: int = Field(default=1, ge=1, le=50)
    page_size: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be blank or whitespace-only.")
        return cleaned


class QuotaInfo(BaseModel):
    """Upstream provider API quota snapshot."""

    limit: int | None = None
    remaining: int | None = None
    reset_at: datetime | None = None


class ProviderResult(BaseModel):
    """Normalized search result returned by a discovery provider."""

    title: str
    url: str
    snippet: str = ""
    published_at: datetime | None = None
    source_provider: str
    raw_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderSearchOutcome(BaseModel):
    """Result envelope for a single provider execution (never crashes aggregator)."""

    provider_name: str
    query: str
    results: list[ProviderResult] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    success: bool = True
    error_kind: NetworkErrorKind | None = None
    error_message: str | None = None
    quota: QuotaInfo | None = None


class ProviderHealthSnapshot(BaseModel):
    """Live health, circuit-breaker, and quota status for a provider."""

    name: str
    enabled: bool = True
    circuit_state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    last_error: str | None = None
    last_error_kind: NetworkErrorKind | None = None
    avg_latency_ms: float = 0.0
    quota: QuotaInfo | None = None


class AggregatedResult(BaseModel):
    """Deduplicated discovery result before content extraction and final packing."""

    title: str
    url: str
    canonical_url: str
    domain: str
    snippet: str = ""
    published_at: datetime | None = None
    source_provider: str
    contributing_providers: list[str] = Field(default_factory=list)
    provider_ranks: dict[str, int] = Field(default_factory=dict)
    raw_scores: dict[str, float] = Field(default_factory=dict)
    relevance_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractedDocument(BaseModel):
    """Cleaned webpage content and metadata."""

    url: str
    final_url: str
    canonical_url: str
    domain: str
    title: str = ""
    markdown_content: str = ""
    description: str | None = None
    language: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    extraction_status: ExtractionStatus = ExtractionStatus.SNIPPET_FALLBACK
    warnings: list[str] = Field(default_factory=list)
    source_provider: str = ""
    untrusted_content: bool = True


class RankedChunk(BaseModel):
    """Single ranked passage within a search result item."""

    chunk_id: str = ""
    index: int = Field(ge=0)
    content: str
    heading_context: str = ""
    token_estimate: int = Field(ge=0)
    char_count: int = Field(ge=0)
    score: float = 0.0


class SearchResultItem(BaseModel):
    """LLM-ready search result with source attribution and untrusted-content marker."""

    title: str
    url: str
    canonical_url: str
    domain: str
    source_provider: str
    contributing_providers: list[str] = Field(default_factory=list)
    author: str | None = None
    published_at: datetime | None = None
    relevance_score: float = 0.0
    extraction_status: ExtractionStatus = ExtractionStatus.SNIPPET_FALLBACK
    untrusted_content: bool = True
    chunks: list[RankedChunk] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Top-level structured search response."""

    request_id: str
    query: str
    planned_queries: list[str]
    mode: SearchMode
    category: SearchCategory
    total_results: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    token_estimate: int = Field(ge=0)
    char_count: int = Field(ge=0)
    truncated: bool = False
    partial_failure: bool = False
    provider_warnings: list[str] = Field(default_factory=list)
    results: list[SearchResultItem] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class ErrorDetail(BaseModel):
    """Structured error payload."""

    code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Consistent API error envelope."""

    error: ErrorDetail


class ReadResponse(BaseModel):
    """Structured response for /api/v1/read URL fetch and extraction."""

    request_id: str
    url: str
    final_url: str
    canonical_url: str
    domain: str
    title: str = ""
    author: str | None = None
    published_at: datetime | None = None
    description: str | None = None
    language: str | None = None
    extraction_status: ExtractionStatus = ExtractionStatus.SNIPPET_FALLBACK
    untrusted_content: bool = True
    token_estimate: int = Field(ge=0)
    char_count: int = Field(ge=0)
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)
    chunks: list[RankedChunk] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Lightweight liveness and local readiness status."""

    status: str
    liveness: bool
    readiness: bool
    cache_ready: bool
    uptime_s: float
    version: str = "0.1.0"


class ProvidersStatusResponse(BaseModel):
    """Sanitized provider health, circuit-breaker, and quota status."""

    providers: list[ProviderHealthSnapshot] = Field(default_factory=list)
