"""Application settings loaded from environment variables and .env files."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated configuration for LLM Search."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Security & Rate Limiting
    api_keys: str = Field(
        default="dev-local-key-change-me",
        description="Comma-separated API keys for REST and remote MCP auth.",
    )
    rate_limit_rpm: int = Field(default=60, ge=1)

    # Search Providers
    searxng_base_url: str = Field(default="http://searxng:8080")
    github_token: SecretStr | None = Field(default=None)
    crossref_mailto: str | None = Field(default=None)
    stackexchange_key: SecretStr | None = Field(default=None)

    # Resource & Concurrency Limits (2-core / 8GB RAM defaults)
    extraction_workers: int = Field(default=2, ge=1, le=16)
    global_max_fetches: int = Field(default=5, ge=1, le=50)
    http_pool_max_connections: int = Field(default=20, ge=1, le=200)
    quick_max_fetches: int = Field(default=5, ge=1, le=20)
    deep_max_fetches: int = Field(default=10, ge=1, le=50)

    # Timeouts & Payload Caps
    fetch_connect_timeout_s: float = Field(default=1.5, gt=0.0)
    fetch_read_timeout_s: float = Field(default=3.0, gt=0.0)
    provider_timeout_s: float = Field(default=4.0, gt=0.0)
    max_response_bytes: int = Field(default=2_097_152, gt=0)
    max_redirects: int = Field(default=3, ge=0, le=10)

    # Circuit Breaker
    cb_failure_threshold: int = Field(default=3, ge=1)
    cb_recovery_timeout_s: float = Field(default=30.0, gt=0.0)

    # Conservative Token & Character Budget
    chars_per_token_estimate: float = Field(default=3.0, gt=0.0)
    token_safety_margin: float = Field(default=0.9, gt=0.0, le=1.0)
    default_max_tokens: int = Field(default=4000, ge=1)
    default_max_chars: int = Field(default=12000, ge=1)

    # SQLite Cache
    cache_db_path: str = Field(default="/srv/data/llm-search/cache.db")
    cache_max_mb: int = Field(default=512, gt=0)
    cache_ttl_news_s: int = Field(default=900, ge=1)
    cache_ttl_web_s: int = Field(default=21600, ge=1)
    cache_ttl_docs_s: int = Field(default=86400, ge=1)
    cache_cleanup_interval_s: int = Field(default=600, ge=10)

    # MCP stdio -> REST routing & Streamable HTTP Host validation
    mcp_stdio_rest_url: str = Field(default="http://127.0.0.1:8000")
    mcp_allowed_hosts: str = Field(
        default="127.0.0.1:*,localhost:*",
        description="Comma-separated allowed Host headers for MCP Streamable HTTP.",
    )

    @field_validator("github_token", "stackexchange_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("crossref_mailto", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def parsed_api_keys(self) -> list[str]:
        """Return non-empty API keys parsed from the comma-separated setting."""
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def parsed_mcp_allowed_hosts(self) -> list[str]:
        """Return non-empty allowed Host patterns for MCP Streamable HTTP."""
        return [h.strip() for h in self.mcp_allowed_hosts.split(",") if h.strip()]

    @property
    def effective_max_tokens_default(self) -> int:
        """Default token budget after applying the conservative safety margin."""
        return max(1, int(self.default_max_tokens * self.token_safety_margin))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
