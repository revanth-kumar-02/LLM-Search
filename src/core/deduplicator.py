"""URL canonicalization and cross-provider result deduplication."""

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.core.models import AggregatedResult, ProviderResult

_TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "utm_id",
        "fbclid",
        "gclid",
        "dclid",
        "mc_cid",
        "mc_eid",
        "yclid",
        "igshid",
        "si",
    }
)


def canonicalize_url(url: str, normalize_http_to_https: bool = True) -> str:
    """Normalize a URL into a deterministic canonical form without dropping resource params."""
    parts = urlsplit(url.strip())
    orig_scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower().rstrip(".")
    port = parts.port

    # Strip default ports before upgrading http -> https in canonical form.
    if (orig_scheme == "http" and port == 80) or (orig_scheme == "https" and port == 443):
        port = None

    scheme = "https" if (normalize_http_to_https and orig_scheme == "http") else orig_scheme

    # Format netloc preserving IPv6 brackets if needed.
    if ":" in hostname and not hostname.startswith("["):
        host_fmt = f"[{hostname}]"
    else:
        host_fmt = hostname
    netloc = f"{host_fmt}:{port}" if port is not None else host_fmt

    # Normalize path: collapse trailing slash on non-root paths; keep "/" for root.
    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    # Filter tracking parameters while preserving all resource-identifying params.
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    filtered_params.sort(key=lambda kv: (kv[0], kv[1]))
    query = urlencode(filtered_params, doseq=True)

    # Drop fragment (#...).
    return urlunsplit((scheme, netloc, path, query, ""))


def extract_domain(url: str) -> str:
    """Extract normalized hostname from a URL."""
    return (urlsplit(url).hostname or "").lower().rstrip(".")


def deduplicate_results(
    provider_batches: list[list[ProviderResult]],
) -> list[AggregatedResult]:
    """Deduplicate results across providers by canonical URL while merging attribution."""
    merged: dict[str, AggregatedResult] = {}

    for batch in provider_batches:
        for rank_idx, item in enumerate(batch, start=1):
            canon = canonicalize_url(item.url)
            domain = extract_domain(canon)

            if canon not in merged:
                merged[canon] = AggregatedResult(
                    title=item.title.strip() or item.url,
                    url=item.url,
                    canonical_url=canon,
                    domain=domain,
                    snippet=item.snippet.strip(),
                    published_at=item.published_at,
                    source_provider=item.source_provider,
                    contributing_providers=[item.source_provider],
                    provider_ranks={item.source_provider: rank_idx},
                    raw_scores=(
                        {item.source_provider: item.raw_score}
                        if item.raw_score is not None
                        else {}
                    ),
                    metadata=dict(item.metadata),
                )
                continue

            existing = merged[canon]
            if item.source_provider not in existing.contributing_providers:
                existing.contributing_providers.append(item.source_provider)

            # Keep best (lowest) rank per provider across sub-queries.
            prev_rank = existing.provider_ranks.get(item.source_provider)
            if prev_rank is None or rank_idx < prev_rank:
                existing.provider_ranks[item.source_provider] = rank_idx

            if item.raw_score is not None:
                prev_score = existing.raw_scores.get(item.source_provider)
                if prev_score is None or item.raw_score > prev_score:
                    existing.raw_scores[item.source_provider] = item.raw_score

            # Prefer HTTPS original URL over HTTP if both appeared.
            if existing.url.startswith("http://") and item.url.startswith("https://"):
                existing.url = item.url

            # Keep richer snippet/title if existing is shorter or empty.
            candidate_snippet = item.snippet.strip()
            if len(candidate_snippet) > len(existing.snippet):
                existing.snippet = candidate_snippet

            candidate_title = item.title.strip()
            if len(candidate_title) > len(existing.title) and existing.title == existing.url:
                existing.title = candidate_title

            if existing.published_at is None and item.published_at is not None:
                existing.published_at = item.published_at

            for key, val in item.metadata.items():
                if key not in existing.metadata and val is not None:
                    existing.metadata[key] = val

    return list(merged.values())
