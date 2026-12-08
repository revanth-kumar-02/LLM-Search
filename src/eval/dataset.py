"""Version-controlled Search Quality Evaluation dataset."""

from typing import Literal

from pydantic import BaseModel, Field

from src.core.models import SearchCategory


class EvalQueryCase(BaseModel):
    """Single evaluation query with optional curated ground-truth canonical URLs."""

    case_id: str
    query: str
    query_type: Literal[
        "general",
        "news",
        "technical_docs",
        "github_repo",
        "academic",
        "wikipedia",
        "exact_identifier",
        "ambiguous",
        "multi_part",
    ]
    expected_category: SearchCategory
    relevant_canonical_urls: list[str] = Field(default_factory=list)
    ground_truth_source: Literal["curated", "synthetic"] = "curated"


DEFAULT_EVAL_DATASET: list[EvalQueryCase] = [
    EvalQueryCase(
        case_id="gen-1",
        query="how does HTTPX async connection pooling work",
        query_type="general",
        expected_category=SearchCategory.CODE,
        relevant_canonical_urls=["https://www.python-httpx.org/async"],
        ground_truth_source="curated",
    ),
    EvalQueryCase(
        case_id="news-1",
        query="latest python 3.12 security release headlines",
        query_type="news",
        expected_category=SearchCategory.NEWS,
        relevant_canonical_urls=["https://www.python.org/downloads"],
        ground_truth_source="curated",
    ),
    EvalQueryCase(
        case_id="tech-1",
        query="fastapi lifespan context manager middleware",
        query_type="technical_docs",
        expected_category=SearchCategory.CODE,
        relevant_canonical_urls=["https://fastapi.tiangolo.com/advanced/events"],
        ground_truth_source="curated",
    ),
    EvalQueryCase(
        case_id="gh-1",
        query="encode httpx async python repository",
        query_type="github_repo",
        expected_category=SearchCategory.CODE,
        relevant_canonical_urls=["https://github.com/encode/httpx"],
        ground_truth_source="curated",
    ),
    EvalQueryCase(
        case_id="acad-1",
        query="BM25 okapi retrieval paper empirical study",
        query_type="academic",
        expected_category=SearchCategory.ACADEMIC,
        relevant_canonical_urls=["https://arxiv.org/abs/0906.0001"],
        ground_truth_source="synthetic",
    ),
    EvalQueryCase(
        case_id="wiki-1",
        query="Okapi BM25 ranking function",
        query_type="wikipedia",
        expected_category=SearchCategory.GENERAL,
        relevant_canonical_urls=["https://en.wikipedia.org/wiki/Okapi_BM25"],
        ground_truth_source="curated",
    ),
    EvalQueryCase(
        case_id="id-1",
        query="SafeFetcher._resolve_and_pin",
        query_type="exact_identifier",
        expected_category=SearchCategory.GENERAL,
        relevant_canonical_urls=["https://docs.example.com/safefetcher"],
        ground_truth_source="synthetic",
    ),
    EvalQueryCase(
        case_id="ambig-1",
        query="apple",
        query_type="ambiguous",
        expected_category=SearchCategory.GENERAL,
        relevant_canonical_urls=[],
        ground_truth_source="curated",
    ),
    EvalQueryCase(
        case_id="multi-1",
        query="compare SQLite WAL mode vs rollback journal concurrency and checkpointing",
        query_type="multi_part",
        expected_category=SearchCategory.GENERAL,
        relevant_canonical_urls=["https://www.sqlite.org/wal.html"],
        ground_truth_source="curated",
    ),
]
