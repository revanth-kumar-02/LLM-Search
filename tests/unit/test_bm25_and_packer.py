"""Unit tests for code-aware BM25 ranking and TokenBudgetPacker."""

from src.chunking.chunker import DocumentChunk
from src.core.ranker import BM25ChunkRanker, TokenBudgetPacker, code_aware_tokenize


def _chunk(
    idx: int,
    content: str,
    title: str = "Doc",
    heading: str = "",
    url: str = "https://example.com/a",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"c-{idx}",
        index=idx,
        content=content,
        heading_context=heading,
        url=url,
        canonical_url=url,
        title=title,
        source_provider="github",
        char_count=len(content),
        token_estimate=len(content) // 3,
    )


def test_code_aware_tokenizer_preserves_identifiers_and_splits_subtokens() -> None:
    """Tokenizer handles snake_case, camelCase, dotted names, and API routes."""
    toks = code_aware_tokenize("Call httpx.AsyncClient.get_user_by_id at /api/v1/search")
    assert "httpx.asyncclient.get_user_by_id" in toks
    assert "httpx" in toks
    assert "async" in toks
    assert "client" in toks
    assert "get_user_by_id" in toks
    assert "user" in toks
    assert "/api/v1/search" in toks
    assert "search" in toks


def test_bm25_ranks_exact_identifiers_and_boosts_titles_deterministically() -> None:
    """BM25 prioritizes exact identifier matches, title/heading boosts, and handles empty q."""
    c0 = _chunk(0, "General overview of web frameworks.", title="Intro", url="https://a.com/1")
    c1 = _chunk(
        1,
        "Use SafeFetcher._resolve_and_pin for DNS pinning.",
        title="SafeFetcher Guide",
        heading="DNS Pinning",
        url="https://a.com/2",
    )
    c2 = _chunk(
        2,
        "Mentions resolve and pin separately in prose.",
        title="Notes",
        url="https://a.com/3",
    )

    ranker = BM25ChunkRanker()
    ranked = ranker.rank("SafeFetcher._resolve_and_pin", [c0, c1, c2])
    assert ranked[0][0].chunk_id == "c-1"
    assert ranked[0][1] > ranked[1][1]

    # Deterministic on reversed input order.
    ranked_rev = ranker.rank("SafeFetcher._resolve_and_pin", [c2, c1, c0])
    assert [c.chunk_id for c, _ in ranked] == [c.chunk_id for c, _ in ranked_rev]

    # Empty query returns deterministic order with 0.0 scores.
    empty_q = ranker.rank("", [c2, c0])
    assert [s for _, s in empty_q] == [0.0, 0.0]


def test_token_budget_packer_enforces_token_char_margin_and_redundancy() -> None:
    """Packer enforces safety-margined tokens, max_chars, redundancy, and oversized #1 chunk."""
    packer = TokenBudgetPacker(chars_per_token_estimate=3.0, token_safety_margin=0.9)

    c_high = _chunk(0, "Alpha beta gamma delta epsilon.", url="https://a.com/1")
    c_dup = _chunk(1, "Alpha beta gamma delta epsilon.", url="https://a.com/2")
    c_second = _chunk(2, "Zeta eta theta iota kappa.", url="https://a.com/3")
    c_overflow = _chunk(3, "Overflow " * 50, url="https://a.com/4")

    packed = packer.pack(
        [(c_high, 5.0), (c_dup, 4.5), (c_second, 4.0), (c_overflow, 3.0)],
        max_tokens=30,  # effective cap = 27 tokens
        max_chars=120,
    )
    assert [c.chunk_id for c, _ in packed.selected] == ["c-0", "c-2"]
    assert packed.total_tokens_estimate <= 27
    assert packed.total_chars <= 120
    assert packed.truncated is True

    # Oversized #1 chunk is safely clipped to fit both budgets.
    huge = _chunk(9, "word " * 100, url="https://a.com/huge")
    packed_huge = packer.pack([(huge, 10.0)], max_tokens=10, max_chars=25)
    assert len(packed_huge.selected) == 1
    assert packed_huge.total_chars <= 25
    assert packed_huge.total_tokens_estimate <= 9
    assert packed_huge.truncated is True
