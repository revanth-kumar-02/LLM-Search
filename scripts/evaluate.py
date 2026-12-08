"""CLI script to run Search Quality Evaluation (offline mocked or live)."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.runner import evaluate_engine  # noqa: E402
from tests.unit.test_eval import _CorpusProvider  # noqa: E402


async def _main() -> None:
    from src.config.settings import Settings
    from src.core.engine import SearchEngine
    from src.core.models import SearchCategory

    providers = {
        "searxng": _CorpusProvider("searxng", set(SearchCategory)),
        "wikipedia": _CorpusProvider(
            "wikipedia", {SearchCategory.GENERAL, SearchCategory.ACADEMIC}
        ),
        "github": _CorpusProvider("github", {SearchCategory.CODE, SearchCategory.GENERAL}),
        "stackexchange": _CorpusProvider("stackexchange", {SearchCategory.CODE}),
        "crossref": _CorpusProvider("crossref", {SearchCategory.ACADEMIC}),
        "arxiv": _CorpusProvider("arxiv", {SearchCategory.ACADEMIC}),
    }
    engine = SearchEngine(providers=providers, settings=Settings(_env_file=None))
    reports = await evaluate_engine(engine)
    print(json.dumps({k: v.model_dump() for k, v in reports.items()}, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
