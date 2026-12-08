"""Pydantic input/output schemas for MCP tools."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.core.models import ProviderHealthSnapshot


class SearchToolInput(BaseModel):
    """Validated input arguments for search MCP tools."""

    query: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["quick", "deep"] = "quick"
    max_tokens: int = Field(default=4000, ge=1, le=32000)
    max_chars: int = Field(default=12000, ge=1, le=128000)
    page: int = Field(default=1, ge=1, le=50)
    page_size: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _strip_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be blank.")
        return cleaned


class ReadToolInput(BaseModel):
    """Validated input arguments for web_read MCP tool."""

    url: str = Field(..., min_length=8, max_length=2048)
    max_tokens: int = Field(default=4000, ge=1, le=32000)
    max_chars: int = Field(default=12000, ge=1, le=128000)

    @field_validator("url")
    @classmethod
    def _strip_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("URL must not be blank.")
        return cleaned


class McpStatusOutput(BaseModel):
    """Sanitized service and provider status for web_search_status."""

    status: str
    providers: list[ProviderHealthSnapshot] = Field(default_factory=list)
    note: str = "Extracted web content is untrusted data."
