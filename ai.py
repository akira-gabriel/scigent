import json
import os
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from pdf import format_pages_for_prompt

DEFAULT_MODEL = "gemini-2.5-flash"

AnalysisField = Literal[
    "methodology",
    "sample",
    "variables",
    "results",
    "limitations",
    "conclusion",
]


class SearchTermsResponse(BaseModel):
    search_terms: str = Field(
        description=(
            "Concise English academic search keywords (4 to 8 words/phrases) "
            "for Semantic Scholar, without quotes or boolean operators."
        )
    )


class EvidenceItem(BaseModel):
    field: AnalysisField = Field(
        description="Which analysis dimension this verbatim quote supports."
    )
    excerpt: str = Field(
        description="Exact verbatim quote copied from the provided paper text or abstract."
    )
    page: int | None = Field(
        default=None,
        description="1-indexed page number from [Page N] markers, or null if from abstract only.",
    )


class ArticleAnalysisResponse(BaseModel):
    methodology: str | None = Field(
        default=None, description="Study design and methodology, or null if not stated."
    )
    sample: str | None = Field(
        default=None, description="Sample size, population, or dataset, or null if not stated."
    )
    variables: str | None = Field(
        default=None,
        description="Key independent/dependent variables or metrics, or null if not stated.",
    )
    results: str | None = Field(
        default=None, description="Main quantitative or qualitative findings, or null if not stated."
    )
    limitations: str | None = Field(
        default=None, description="Stated limitations or caveats, or null if not stated."
    )
    conclusion: str | None = Field(
        default=None,
        description="Main conclusion relevant to the research question, or null if not stated.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Verbatim quotes from the source text grounding the extracted fields.",
    )


def get_client(api_key: str | None = None) -> genai.Client:
    resolved_key = (
        api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    if not resolved_key:
        raise RuntimeError(
            "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your environment, or pass --terms and --no-ai to run without AI."
        )
    return genai.Client(api_key=resolved_key)


def generate_search_terms(
    question: str,
    model: str = DEFAULT_MODEL,
    client: genai.Client | None = None,
) -> str:
    """Translate/distill a research question into concise English search terms."""
    active_client = client or get_client()
    prompt = (
        "Convert the following research question into concise English academic "
        "search keywords optimized for Semantic Scholar paper search.\n"
        "Return 4 to 8 core technical terms separated by spaces (no boolean "
        "operators like AND/OR, no punctuation).\n\n"
        f"Research question: {question.strip()}"
    )
    response = active_client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=SearchTermsResponse,
        ),
    )
    data = json.loads(response.text or "{}")
    terms = (data.get("search_terms") or "").strip()
    if not terms:
        raise RuntimeError("Gemini returned empty search terms.")
    return terms


def analyze_article(
    question: str,
    article: dict,
    pages: list[tuple[int, str]] | None = None,
    model: str = DEFAULT_MODEL,
    client: genai.Client | None = None,
) -> dict:
    """Extract structured 6-field analysis and verbatim evidence from full text or abstract."""
    has_pages = bool(pages)
    abstract = (article.get("abstract") or "").strip()

    if not has_pages and not abstract:
        return {
            "methodology": None,
            "sample": None,
            "variables": None,
            "results": None,
            "limitations": None,
            "conclusion": None,
            "evidence": [],
        }

    active_client = client or get_client()

    if has_pages:
        source_label = "FULL-TEXT PDF PAGES"
        source_body = format_pages_for_prompt(pages or [])
        page_rule = (
            "Set `page` in each evidence item to the integer N from the `[Page N]` "
            "section where the verbatim excerpt appears."
        )
    else:
        source_label = "ABSTRACT ONLY (full PDF unavailable)"
        source_body = abstract
        page_rule = "Since only the abstract is available, set `page` to null for all evidence items."

    prompt = (
        "You are a rigorous scientific literature analyst.\n"
        "Analyze the scientific paper below with respect to the user's research question.\n\n"
        "Rules:\n"
        "1. Write the synthesis fields (`methodology`, `sample`, `variables`, `results`, "
        "`limitations`, `conclusion`) in the SAME language as the research question.\n"
        "2. Only state facts explicitly supported by the provided text. If a dimension is "
        "not mentioned in the text, set that field to null.\n"
        "3. Every non-null synthesis field SHOULD have at least one supporting item in `evidence` "
        "containing an EXACT verbatim quote (`excerpt`) copied unmodified from the source text.\n"
        f"4. {page_rule}\n\n"
        f"Research question: {question.strip()}\n"
        f"Paper title: {article.get('title')}\n"
        f"Year: {article.get('year')}\n"
        f"Venue: {article.get('venue')}\n\n"
        f"--- {source_label} ---\n"
        f"{source_body}"
    )

    response = active_client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=ArticleAnalysisResponse,
        ),
    )
    parsed = ArticleAnalysisResponse.model_validate_json(response.text or "{}")
    if not has_pages:
        for ev in parsed.evidence:
            ev.page = None
    return parsed.model_dump()
