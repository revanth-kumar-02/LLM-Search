"""Repeatable evaluation runner for quick and deep search modes."""

import time

from src.core.engine import SearchEngine
from src.core.models import SearchMode, SearchRequest, SearchResponse
from src.eval.dataset import DEFAULT_EVAL_DATASET, EvalQueryCase
from src.eval.metrics import ModeEvalReport, aggregate_mode_report


async def evaluate_engine(
    engine: SearchEngine,
    dataset: list[EvalQueryCase] | None = None,
    modes: tuple[SearchMode, ...] = (SearchMode.QUICK, SearchMode.DEEP),
) -> dict[str, ModeEvalReport]:
    """Run SearchEngine across dataset for each mode and compute ModeEvalReports."""
    cases = dataset or DEFAULT_EVAL_DATASET
    reports: dict[str, ModeEvalReport] = {}

    for mode in modes:
        responses: list[SearchResponse] = []
        gt_urls: list[list[str]] = []
        cat_matches: list[bool] = []
        latencies_ms: list[float] = []

        for case in cases:
            t0 = time.perf_counter()
            resp = await engine.search(
                SearchRequest(query=case.query, mode=mode, page_size=10),
                infer_category=True,
            )
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            responses.append(resp)
            gt_urls.append(case.relevant_canonical_urls)
            cat_matches.append(resp.category == case.expected_category)
            latencies_ms.append(elapsed)

        reports[mode.value] = aggregate_mode_report(
            mode=mode.value,
            responses=responses,
            ground_truth_urls=gt_urls,
            category_matches=cat_matches,
            latencies_ms=latencies_ms,
        )

    return reports
