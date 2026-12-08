"""Deterministic aggregation ranking, code-aware BM25 chunk ranking, and token packing."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from src.chunking.chunker import DocumentChunk
from src.core.models import AggregatedResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CODE_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_SUB_SPLIT_RE = re.compile(r"[._/:-]+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def code_aware_tokenize(text: str) -> list[str]:
    """Tokenize natural language while preserving exact technical identifiers and sub-tokens."""
    if not text:
        return []

    tokens: list[str] = []
    for raw in _CODE_RAW_TOKEN_RE.findall(text):
        cleaned = raw.strip(".:-")
        if not cleaned or cleaned == "/":
            continue
        exact_lower = cleaned.lower()
        tokens.append(exact_lower)

        # Emit dot/slash/colon-separated segments (e.g., get_user_by_id, AsyncClient).
        for seg in re.split(r"[./:]+", cleaned):
            seg_l = seg.lower()
            if seg_l and seg_l != exact_lower and seg_l not in tokens:
                tokens.append(seg_l)

        # Split camelCase/PascalCase and underscore/hyphen delimiters into sub-tokens.
        camel_expanded = _CAMEL_SPLIT_RE.sub(r"\1 \2", cleaned)
        for piece in camel_expanded.split():
            for sub in _SUB_SPLIT_RE.split(piece):
                sub_l = sub.lower()
                if sub_l and sub_l != exact_lower and sub_l not in tokens:
                    tokens.append(sub_l)
    return tokens


def _recency_bonus(published_at: datetime | None, now: datetime) -> float:
    if published_at is None:
        return 0.0
    dt = published_at if published_at.tzinfo else published_at.replace(tzinfo=UTC)
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    # Bounded 0.0 - 0.10 decay over ~1 year.
    return round(0.10 / (1.0 + (age_days / 30.0)), 4)


class AggregationRanker:
    """Deterministic multi-signal ranker using RRF, consensus, text overlap, and recency."""

    def __init__(self, rrf_k: float = 60.0) -> None:
        self.rrf_k = rrf_k

    def score_and_rank(
        self,
        query: str,
        results: list[AggregatedResult],
        now: datetime | None = None,
    ) -> list[AggregatedResult]:
        """Score aggregated results deterministically and sort with stable tie-breaking."""
        if not results:
            return []

        ref_now = now or datetime.now(tz=UTC)
        q_tokens = _tokenize(query)

        scored: list[AggregatedResult] = []
        for item in results:
            # 1. Reciprocal Rank Fusion across contributing providers (prevents volume bias).
            rrf_score = sum(
                1.0 / (self.rrf_k + rank) for rank in item.provider_ranks.values()
            )
            # Scale RRF into a readable [0, ~1] range.
            rrf_scaled = rrf_score * self.rrf_k

            # 2. Multi-provider consensus bonus.
            consensus_bonus = 0.25 * max(0, len(item.contributing_providers) - 1)

            # 3. Query-term overlap in title and snippet.
            if q_tokens:
                title_tokens = _tokenize(item.title)
                snippet_tokens = _tokenize(item.snippet)
                title_overlap = len(q_tokens & title_tokens) / len(q_tokens)
                snippet_overlap = len(q_tokens & snippet_tokens) / len(q_tokens)
            else:
                title_overlap = 0.0
                snippet_overlap = 0.0

            # 4. Bounded recency signal.
            recency = _recency_bonus(item.published_at, ref_now)

            total_score = round(
                rrf_scaled
                + consensus_bonus
                + (0.50 * title_overlap)
                + (0.25 * snippet_overlap)
                + recency,
                6,
            )
            item.relevance_score = total_score
            scored.append(item)

        # Deterministic sort: highest score first, canonical_url ascending on ties.
        scored.sort(key=lambda r: (-r.relevance_score, r.canonical_url))
        return scored


def paginate_results(
    results: list[AggregatedResult],
    page: int,
    page_size: int,
) -> list[AggregatedResult]:
    """Slice globally ranked, deduplicated results by 1-based page and page_size."""
    start = (page - 1) * page_size
    end = start + page_size
    return results[start:end]


class BM25ChunkRanker:
    """Dependency-free, deterministic Okapi BM25 ranker with title/heading/identifier boosts."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 1.5,
        heading_boost: float = 1.25,
        exact_identifier_boost: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.heading_boost = heading_boost
        self.exact_identifier_boost = exact_identifier_boost

    def rank(
        self,
        query: str,
        chunks: list[DocumentChunk],
    ) -> list[tuple[DocumentChunk, float]]:
        """Score and deterministically sort DocumentChunks against query."""
        if not chunks:
            return []

        q_tokens = code_aware_tokenize(query)
        if not q_tokens:
            ordered = sorted(chunks, key=lambda c: (c.canonical_url, c.index))
            return [(c, 0.0) for c in ordered]

        # Extract raw exact identifiers (tokens containing _, ., /, :, or mixed case).
        exact_q_ids = {
            raw.strip(".:/-").lower()
            for raw in _CODE_RAW_TOKEN_RE.findall(query)
            if any(ch in raw for ch in ("_", ".", "/", ":"))
            or (any(ch.isupper() for ch in raw) and any(ch.islower() for ch in raw))
        }

        doc_tokens_list = [code_aware_tokenize(c.content) for c in chunks]
        doc_tf_list = [Counter(toks) for toks in doc_tokens_list]
        doc_lengths = [len(toks) for toks in doc_tokens_list]
        avg_dl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 1.0
        if avg_dl <= 0:
            avg_dl = 1.0

        n_docs = len(chunks)
        unique_q = list(dict.fromkeys(q_tokens))
        df: dict[str, int] = {
            term: sum(1 for tf in doc_tf_list if tf.get(term, 0) > 0)
            for term in unique_q
        }

        scored: list[tuple[DocumentChunk, float]] = []
        for idx, chunk in enumerate(chunks):
            tf_map = doc_tf_list[idx]
            dl = doc_lengths[idx]
            bm25_score = 0.0

            for term in unique_q:
                freq = tf_map.get(term, 0)
                if freq <= 0:
                    continue
                n_qi = df[term]
                idf = math.log((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                bm25_score += idf * ((freq * (self.k1 + 1.0)) / denom)

            title_toks = set(code_aware_tokenize(chunk.title))
            heading_toks = set(code_aware_tokenize(chunk.heading_context))
            q_set = set(unique_q)

            title_overlap = len(q_set & title_toks) / len(q_set)
            heading_overlap = len(q_set & heading_toks) / len(q_set)

            exact_bonus = 0.0
            if exact_q_ids:
                exact_hits = sum(1 for eid in exact_q_ids if tf_map.get(eid, 0) > 0)
                exact_bonus = self.exact_identifier_boost * (exact_hits / len(exact_q_ids))

            total = round(
                bm25_score
                + (self.title_boost * title_overlap)
                + (self.heading_boost * heading_overlap)
                + exact_bonus,
                6,
            )
            scored.append((chunk, total))

        scored.sort(key=lambda pair: (-pair[1], pair[0].canonical_url, pair[0].index))
        return scored


@dataclass
class PackedContext:
    """Result of TokenBudgetPacker selection."""

    selected: list[tuple[DocumentChunk, float]]
    total_tokens_estimate: int
    total_chars: int
    truncated: bool


class TokenBudgetPacker:
    """Selects highest-value non-redundant chunks within conservative token and char caps."""

    def __init__(
        self,
        chars_per_token_estimate: float = 3.0,
        token_safety_margin: float = 0.9,
        redundancy_threshold: float = 0.85,
    ) -> None:
        if chars_per_token_estimate <= 0:
            raise ValueError("chars_per_token_estimate must be > 0")
        if not (0.0 < token_safety_margin <= 1.0):
            raise ValueError("token_safety_margin must be in (0, 1]")
        self.chars_per_token_estimate = chars_per_token_estimate
        self.token_safety_margin = token_safety_margin
        self.redundancy_threshold = redundancy_threshold

    def estimate_tokens(self, text: str) -> int:
        """Conservative approximate token count (not an exact model tokenizer)."""
        return math.ceil(len(text) / self.chars_per_token_estimate) if text else 0

    def pack(
        self,
        ranked_chunks: list[tuple[DocumentChunk, float]],
        max_tokens: int,
        max_chars: int,
    ) -> PackedContext:
        """Pack ranked chunks up to both effective token budget and max_chars."""
        if not ranked_chunks or max_tokens <= 0 or max_chars <= 0:
            return PackedContext(
                selected=[], total_tokens_estimate=0, total_chars=0, truncated=False
            )

        effective_token_cap = max(1, int(max_tokens * self.token_safety_margin))
        selected: list[tuple[DocumentChunk, float]] = []
        selected_token_sets: list[set[str]] = []
        used_tokens = 0
        used_chars = 0
        truncated = False

        for chunk, score in ranked_chunks:
            chunk_tokens = self.estimate_tokens(chunk.content)
            chunk_chars = len(chunk.content)

            # Skip near-duplicate chunks already covered by higher-ranked selections.
            cand_set = set(code_aware_tokenize(chunk.content))
            if cand_set and any(
                self._jaccard(cand_set, prev) >= self.redundancy_threshold
                for prev in selected_token_sets
            ):
                continue

            if (used_tokens + chunk_tokens <= effective_token_cap) and (
                used_chars + chunk_chars <= max_chars
            ):
                selected.append((chunk, score))
                selected_token_sets.append(cand_set)
                used_tokens += chunk_tokens
                used_chars += chunk_chars
            else:
                truncated = True
                # If nothing fit yet, safely truncate the #1 chunk to fit both budgets.
                if not selected:
                    max_by_tokens = int(effective_token_cap * self.chars_per_token_estimate)
                    allowed_chars = min(max_chars, max(1, max_by_tokens))
                    clipped = self._safe_clip(chunk.content, allowed_chars)
                    if clipped:
                        clipped_tokens = self.estimate_tokens(clipped)
                        if clipped_tokens <= effective_token_cap and len(clipped) <= max_chars:
                            clipped_chunk = chunk.model_copy(
                                update={
                                    "content": clipped,
                                    "char_count": len(clipped),
                                    "token_estimate": clipped_tokens,
                                }
                            )
                            selected.append((clipped_chunk, score))
                            used_tokens = clipped_tokens
                            used_chars = len(clipped)
                break

        return PackedContext(
            selected=selected,
            total_tokens_estimate=used_tokens,
            total_chars=used_chars,
            truncated=truncated,
        )

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _safe_clip(text: str, max_len: int) -> str:
        if len(text) <= max_len:
            return text
        cut = text.rfind(" ", 0, max_len + 1)
        if cut <= 0:
            cut = max_len
        return text[:cut].rstrip()
