"""Mocked unit tests for Crossref and arXiv academic provider adapters."""

import httpx
import pytest
import respx
from src.core.models import NetworkErrorKind, SearchCategory
from src.providers.arxiv import ArxivProvider
from src.providers.crossref import CrossrefProvider

_SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-01T00:00:00Z</published>
    <title>Retrieval-Augmented Generation Survey</title>
    <summary>We survey retrieval methods for LLMs.</summary>
    <author><name>Jane Doe</name></author>
  </entry>
</feed>
"""


@pytest.mark.asyncio
async def test_crossref_polite_user_agent_and_parsing() -> None:
    """Crossref sends Polite Pool mailto User-Agent and strips JATS abstract tags."""
    with respx.mock:
        route = respx.get("https://api.crossref.org/works").mock(
            return_value=httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1000/xyz",
                                "title": ["BM25 for Neural Retrieval"],
                                "URL": "https://doi.org/10.1000/xyz",
                                "abstract": "<jats:p>Empirical study of BM25.</jats:p>",
                                "published": {"date-parts": [[2025, 6, 15]]},
                                "score": 88.4,
                            }
                        ]
                    }
                },
            )
        )
        cr = CrossrefProvider(mailto="ops@example.org")
        out = await cr.search("BM25", category=SearchCategory.ACADEMIC)

    assert route.called
    assert "mailto:ops@example.org" in route.calls[0].request.headers["User-Agent"]
    assert out.success is True
    assert out.results[0].snippet == "Empirical study of BM25."
    assert out.results[0].published_at is not None
    assert out.results[0].published_at.year == 2025


@pytest.mark.asyncio
async def test_arxiv_atom_xml_and_xxe_safety() -> None:
    """arXiv parses Atom XML via defusedxml and blocks XML entity expansion."""
    with respx.mock:
        respx.get("https://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=_SAMPLE_ARXIV_XML)
        )
        arxiv = ArxivProvider(min_interval_s=0.0)
        out = await arxiv.search("RAG", category=SearchCategory.ACADEMIC)

    assert out.success is True
    assert len(out.results) == 1
    assert out.results[0].title == "Retrieval-Augmented Generation Survey"
    assert out.results[0].metadata["authors"] == ["Jane Doe"]

    # Entity expansion payload must be rejected safely as PARSE_ERROR.
    xxe_xml = """<?xml version="1.0"?>
    <!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>
    <feed xmlns="http://www.w3.org/2005/Atom"><title>&lol2;</title></feed>"""
    with respx.mock:
        respx.get("https://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=xxe_xml)
        )
        bad = await arxiv.search("xxe")
    assert bad.success is False
    assert bad.error_kind == NetworkErrorKind.PARSE_ERROR
