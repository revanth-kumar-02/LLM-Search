"""IR quality, citation validity, extraction, and latency metrics."""

import math
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from src.core.deduplicator import canonicalize_url
from src.core.models import ExtractionStatus, SearchResponse


class ModeEvalReport(BaseModel):
    """Aggregated evaluation metrics for a single SearchMode."""

    mode: str
    total_queries: int
    precision_at_5: float
    recall_at_10: float
    mrr: float
    search_success_rate: float
    empty_result_rate: float
    partial_failure_rate: float
    extraction_success_rate: float
    citation_url_validity_rate: float
    category_accuracy: float
    provider_contribution: dict[str, int] = Field(default_factory=dict)
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_latency_ms: float


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) on a non-empty or empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    frac = rank - low
    return round(ordered[low] + frac * (ordered[high] - ordered[low]), 2)


def is_valid_citation_url(url: str) -> bool:
    """Verify structural HTTP(S) URL validity for returned citations."""
    parts = urlsplit(url.strip())
    return parts.scheme.lower() in {"http", "https"} and bool(parts.hostname)


def compute_ir_metrics(
    retrieved_urls: list[str],
    relevant_urls: list[str],
) -> tuple[float, float, float]:
    """Compute (Precision@5, Recall@10, ReciprocalRank) for a single query."""
    if not relevant_urls:
        return 0.0, 0.0, 0.0

    rel_set = {canonicalize_url(u) for u in relevant_urls}
    canon_retrieved = [canonicalize_url(u) for u in retrieved_urls]

    top5 = canon_retrieved[:5]
    top10 = canon_retrieved[:10]

    p_at_5 = sum(1 for u in top5 if u in rel_set) / 5.0
    r_at_10 = sum(1 for u in dict.fromkeys(top10) if u in rel_set) / len(rel_set)

    rr = 0.0
    for idx, u in enumerate(canon_retrieved, start=1):
        if u in rel_set:
            rr = 1.0 / idx
            break

    return p_at_5, r_at_10, rr


def aggregate_mode_report(
    mode: str,
    responses: list[SearchResponse],
    ground_truth_urls: list[list[str]],
    category_matches: list[bool],
    latencies_ms: list[float],
) -> ModeEvalReport:
    """Aggregate query-level SearchResponses into a ModeEvalReport."""
    n = len(responses)
    if n == 0:
        return ModeEvalReport(
            mode=mode,
            total_queries=0,
            precision_at_5=0.0,
            recall_at_10=0.0,
            mrr=0.0,
            search_success_rate=0.0,
            empty_result_rate=0.0,
            partial_failure_rate=0.0,
            extraction_success_rate=0.0,
            citation_url_validity_rate=0.0,
            category_accuracy=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
            avg_latency_ms=0.0,
        )

    p5_list: list[float] = []
    r10_list: list[float] = []
    rr_list: list[float] = []

    non_empty = 0
    partial_failures = 0
    total_items = 0
    extracted_items = 0
    valid_citations = 0
    provider_counts: dict[str, int] = {}

    for resp, rel_urls in zip(responses, ground_truth_urls, strict=True):
        if resp.results:
            non_empty += 1
        if resp.partial_failure:
            partial_failures += 1

        if rel_urls:
            p5, r10, rr = compute_ir_metrics([r.canonical_url for r in resp.results], rel_urls)
            p5_list.append(p5)
            r10_list.append(r10)
            rr_list.append(rr)

        for item in resp.results:
            total_items += 1
            if item.extraction_status == ExtractionStatus.EXTRACTED:
                extracted_items += 1
            if is_valid_citation_url(item.url) and is_valid_citation_url(item.canonical_url):
                valid_citations += 1
            for prov in item.contributing_providers or [item.source_provider]:
                provider_counts[prov] = provider_counts.get(prov, 0) + 1

    return ModeEvalReport(
        mode=mode,
        total_queries=n,
        precision_at_5=round(sum(p5_list) / len(p5_list), 4) if p5_list else 0.0,
        recall_at_10=round(sum(r10_list) / len(r10_list), 4) if r10_list else 0.0,
        mrr=round(sum(rr_list) / len(rr_list), 4) if rr_list else 0.0,
        search_success_rate=round(non_empty / n, 4),
        empty_result_rate=round((n - non_empty) / n, 4),
        partial_failure_rate=round(partial_failures / n, 4),
        extraction_success_rate=round(extracted_items / total_items, 4) if total_items else 0.0,
        citation_url_validity_rate=round(valid_citations / total_items, 4) if total_items else 0.0,
        category_accuracy=round(sum(1 for m in category_matches if m) / n, 4),
        provider_contribution=provider_counts,
        p50_latency_ms=percentile(latencies_ms, 50.0),
        p95_latency_ms=percentile(latencies_ms, 95.0),
        p99_latency_ms=percentile(latencies_ms, 99.0),
        avg_latency_ms=round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
    )
