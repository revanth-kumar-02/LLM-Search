"""Unit tests for configuration validation and bounds."""

import pytest
from pydantic import ValidationError
from src.config.settings import Settings


def test_default_settings_valid() -> None:
    """Default settings satisfy 2-core / 8GB HP laptop bounds."""
    settings = Settings(_env_file=None)
    assert settings.extraction_workers == 2
    assert settings.global_max_fetches == 5
    assert settings.http_pool_max_connections == 20
    assert settings.quick_max_fetches == 5
    assert settings.deep_max_fetches == 10
    assert settings.chars_per_token_estimate == 3.0
    assert settings.token_safety_margin == 0.9
    assert settings.effective_max_tokens_default == 3600
    assert settings.parsed_api_keys == ["dev-local-key-change-me"]
    assert settings.github_token is None


def test_api_keys_parsing() -> None:
    """Comma-separated API keys parse cleanly ignoring whitespace/empties."""
    settings = Settings(_env_file=None, api_keys=" key1 , , key2,key3 ")
    assert settings.parsed_api_keys == ["key1", "key2", "key3"]


def test_empty_optional_secrets_become_none() -> None:
    """Blank optional token strings normalize to None."""
    settings = Settings(
        _env_file=None,
        github_token="   ",
        stackexchange_key="",
        crossref_mailto="  ",
    )
    assert settings.github_token is None
    assert settings.stackexchange_key is None
    assert settings.crossref_mailto is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("extraction_workers", 0),
        ("chars_per_token_estimate", 0.0),
        ("chars_per_token_estimate", -1.5),
        ("token_safety_margin", 0.0),
        ("token_safety_margin", 1.1),
        ("max_response_bytes", 0),
        ("cache_max_mb", 0),
        ("cb_failure_threshold", 0),
        ("cb_recovery_timeout_s", 0.0),
    ],
)
def test_invalid_bounds_rejected(field: str, value: object) -> None:
    """Invalid resource, budget, and circuit-breaker bounds raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})
