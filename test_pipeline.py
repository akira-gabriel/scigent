import json
from types import SimpleNamespace
import pytest
import requests

from ai import analyze_article, generate_search_terms, get_client
from pdf import download_pdf, extract_pdf_pages, format_pages_for_prompt
from scigent import main, run_pipeline
from search import _parse_s2_paper, _reconstruct_openalex_abstract, search_articles


class DummyResponse:
    def __init__(self, status_code=200, json_data=None, content=b""):
        self.status_code = status_code
        self._json_data = json_data or {}
        self._content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_data

    def iter_content(self, chunk_size=16384):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DummySession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


class FakeGeminiModels:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        payload = self.outputs.pop(0)
        return SimpleNamespace(text=json.dumps(payload))


class FakeGeminiClient:
    def __init__(self, outputs):
        self.models = FakeGeminiModels(outputs)


def test_parse_s2_paper_builds_arxiv_pdf():
    parsed = _parse_s2_paper(
        {
            "paperId": "s2_abc",
            "externalIds": {"DOI": "10.1000/test", "ArXiv": "2401.12345", "PubMed": 98765},
            "url": "https://semanticscholar.org/paper/s2_abc",
            "title": "  Transformer Architectures  ",
            "abstract": "Attention is all you need.",
            "year": 2024,
            "venue": "NeurIPS",
            "publicationTypes": ["JournalArticle", "Review"],
            "openAccessPdf": None,
        }
    )
    assert parsed is not None
    assert parsed["s2_id"] == "s2_abc"
    assert parsed["pmid"] == "98765"
    assert parsed["pdf_url"] == "https://arxiv.org/pdf/2401.12345.pdf"
    assert parsed["publication_type"] == "JournalArticle, Review"


def test_search_articles_falls_back_to_openalex():
    assert _reconstruct_openalex_abstract({"Deep": [0], "learning": [1]}) == "Deep learning"

    session = DummySession(
        [
            requests.ConnectionError("S2 unreachable"),
            requests.ConnectionError("S2 unreachable retry 1"),
            requests.ConnectionError("S2 unreachable retry 2"),
            DummyResponse(
                200,
                json_data={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "display_name": "Fallback Paper",
                            "doi": "https://doi.org/10.1234/oa1",
                            "publication_year": 2023,
                            "type": "article",
                            "abstract_inverted_index": {"A": [0], "study.": [1]},
                            "best_oa_location": {"pdf_url": "https://example.org/oa1.pdf"},
                            "primary_location": {"source": {"display_name": "Nature"}},
                        }
                    ]
                },
            ),
        ]
    )
    papers = search_articles("deep learning", limit=1, session=session)
    assert len(papers) == 1
    assert papers[0]["title"] == "Fallback Paper"
    assert papers[0]["doi"] == "10.1234/oa1"
    assert papers[0]["abstract"] == "A study."


def test_download_and_extract_pdf(tmp_path):
    from pypdf import PdfWriter

    # Reject HTML responses masquerading as PDF URLs
    html_session = DummySession([DummyResponse(200, content=b"<html>Paywall</html>")])
    assert download_pdf("https://example.org/paywall.pdf", dest_dir=tmp_path, session=html_session) is None

    # Create real valid single-page blank PDF bytes in memory
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    pdf_file = tmp_path / "source.pdf"
    with pdf_file.open("wb") as f:
        writer.write(f)
    valid_bytes = pdf_file.read_bytes()

    pdf_session = DummySession([DummyResponse(200, content=valid_bytes)])
    saved_path = download_pdf(
        "https://example.org/real.pdf",
        dest_dir=tmp_path / "downloads",
        filename_stem="paper:1",
        session=pdf_session,
    )
    assert saved_path is not None
    assert extract_pdf_pages(saved_path) == []

    formatted = format_pages_for_prompt([(1, "Intro text"), (2, "Methods text")], max_chars=1000)
    assert "[Page 1]\nIntro text" in formatted
    assert "[Page 2]\nMethods text" in formatted


def test_ai_functions_and_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_client()

    fake_client = FakeGeminiClient(
        [
            {"search_terms": "perovskite solar cell stability"},
            {
                "methodology": "Experimental trial",
                "sample": "10 devices",
                "variables": "PCE, humidity",
                "results": "Retained 95% efficiency",
                "limitations": "Lab scale",
                "conclusion": "High stability",
                "evidence": [
                    {"field": "results", "excerpt": "Devices retained 95% efficiency.", "page": 4}
                ],
            },
        ]
    )

    terms = generate_search_terms("Estabilidade de células perovskita?", client=fake_client)
    assert terms == "perovskite solar cell stability"

    # Abstract-only analysis strips page numbers to None
    analysis = analyze_article(
        "Estabilidade de células perovskita?",
        {"title": "Perovskite Study", "abstract": "Devices retained 95% efficiency.", "year": 2025},
        pages=None,
        client=fake_client,
    )
    assert analysis["results"] == "Retained 95% efficiency"
    assert analysis["evidence"][0]["page"] is None


def test_end_to_end_pipeline_and_cli(tmp_path, capsys):
    db_path = tmp_path / "test.db"
    pdf_dir = tmp_path / "pdfs"

    session = DummySession(
        [
            DummyResponse(
                200,
                json_data={
                    "data": [
                        {
                            "paperId": "s2_001",
                            "externalIds": {"DOI": "10.5555/solar1"},
                            "url": "https://example.org/solar1",
                            "title": "Next-Gen Solar Cells",
                            "abstract": "We measured 28% efficiency across 50 prototypes.",
                            "year": 2026,
                            "venue": "Joule",
                            "publicationTypes": ["JournalArticle"],
                            "openAccessPdf": None,
                        }
                    ]
                },
            )
        ]
    )
    fake_ai = FakeGeminiClient(
        [
            {"search_terms": "next generation solar cell efficiency"},
            {
                "methodology": "Ensaio laboratorial",
                "sample": "50 protótipos",
                "variables": "Eficiência (%)",
                "results": "28% de eficiência medida",
                "limitations": None,
                "conclusion": "Alta eficiência demonstrada",
                "evidence": [
                    {
                        "field": "results",
                        "excerpt": "We measured 28% efficiency across 50 prototypes.",
                        "page": None,
                    }
                ],
            },
        ]
    )

    report = run_pipeline(
        question="Qual a eficiência de células solares de nova geração?",
        limit=1,
        db_path=str(db_path),
        pdf_dir=str(pdf_dir),
        ai_client=fake_ai,
        http_session=session,
        quiet=True,
    )
    assert report["search_terms"] == "next generation solar cell efficiency"
    assert len(report["results"]) == 1
    assert report["results"][0]["analysis"]["results"] == "28% de eficiência medida"

    # Re-running via CLI with --no-ai and --terms reads stored DB state cleanly
    session_rerun = DummySession(
        [
            DummyResponse(
                200,
                json_data={
                    "data": [
                        {
                            "paperId": "s2_001",
                            "externalIds": {"DOI": "10.5555/solar1"},
                            "title": "Next-Gen Solar Cells",
                            "abstract": "We measured 28% efficiency across 50 prototypes.",
                            "year": 2026,
                        }
                    ]
                },
            )
        ]
    )
    # Test CLI --help / argument handling via --json on an offline DB with monkeypatched search
    import scigent as scigent_mod

    orig_search = scigent_mod.search_articles
    scigent_mod.search_articles = lambda q, limit=5, session=None: session_rerun.get("mock").json()["data"] and [
        {
            "s2_id": "s2_001",
            "doi": "10.5555/solar1",
            "title": "Next-Gen Solar Cells",
            "abstract": "We measured 28% efficiency across 50 prototypes.",
            "year": 2026,
        }
    ]
    try:
        rc = main(
            [
                "Qual a eficiência de células solares de nova geração?",
                "--terms",
                "next generation solar cell efficiency",
                "--no-ai",
                "--db",
                str(db_path),
                "--json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["results"][0]["article"]["doi"] == "10.5555/solar1"
    finally:
        scigent_mod.search_articles = orig_search
