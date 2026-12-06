import json
import os
from pathlib import Path
from typing import Literal
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from pdf import format_pages_for_prompt

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite")


def _mask_key(key: str) -> str:
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def _load_dotenv_key(env_file: str | Path = ".env") -> tuple[str | None, str | None]:
    env_path = Path(env_file)
    if not env_path.is_file():
        return None, None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export").strip()
        if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            cleaned = v.strip().strip("\"'").strip()
            if cleaned:
                return cleaned, f".env ({k})"
    return None, None


def _resolve_api_key(api_key: str | None = None) -> tuple[str, str]:
    if api_key and api_key.strip():
        return api_key.strip().strip("\"'").strip(), "--api-key"

    dotenv_val, dotenv_src = _load_dotenv_key()
    if dotenv_val:
        return dotenv_val, dotenv_src or ".env"

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip().strip("\"'").strip(), f"env:{env_name}"

    raise RuntimeError(
        "Missing Gemini API key. Set GEMINI_API_KEY in .env (or environment), "
        "pass --api-key, or pass --terms and --no-ai to run without AI."
    )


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


def get_client(api_key: str | None = None, vertexai: bool | None = None) -> genai.Client:
    resolved_key, source = _resolve_api_key(api_key)
    client = genai.Client(vertexai=vertexai, api_key=resolved_key)
    setattr(client, "_scigent_key", resolved_key)
    setattr(client, "_scigent_key_source", source)
    return client


def _generate_structured(
    active_client,
    model: str,
    prompt: str,
    schema,
):
    cfg = types.GenerateContentConfig(
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=schema,
    )
    candidate_models = [model]
    if model == DEFAULT_MODEL:
        for fallback in FALLBACK_MODELS:
            if fallback not in candidate_models:
                candidate_models.append(fallback)

    raw_key = getattr(active_client, "_scigent_key", None)
    key_source = getattr(active_client, "_scigent_key_source", "custom")

    clients_to_try = [active_client]
    if raw_key and isinstance(active_client, genai.Client) and not active_client.vertexai:
        clients_to_try.append(genai.Client(vertexai=True, api_key=raw_key))

    last_exc: errors.APIError | None = None
    for idx, candidate_client in enumerate(clients_to_try):
        for candidate_model in candidate_models:
            try:
                response = candidate_client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=cfg,
                )
                if idx > 0 and isinstance(active_client, genai.Client):
                    # Promote working Vertex AI Express client in-place for reuse
                    active_client._api_client = candidate_client._api_client
                return response
            except errors.APIError as exc:
                last_exc = exc
                if exc.code == 404:
                    continue
                if exc.code == 401:
                    break
                raise RuntimeError(f"Gemini API error ({exc.code}): {exc.message}") from exc

    assert last_exc is not None
    if last_exc.code == 401 and raw_key:
        masked = _mask_key(raw_key)
        raise RuntimeError(
            f"Gemini API error (401): API key rejected by both AI Studio and Vertex AI "
            f"[source={key_source}, key={masked}, len={len(raw_key)}]. "
            f"Create a fresh key at https://aistudio.google.com/apikey (click 'Copy key') "
            f"and save GEMINI_API_KEY=... in .env or pass --api-key."
        ) from last_exc
    raise RuntimeError(f"Gemini API error ({last_exc.code}): {last_exc.message}") from last_exc


def generate_search_terms(
    question: str,
    model: str = DEFAULT_MODEL,
    client: genai.Client | None = None,
) -> str:
    """Translate/distill a research question into concise English search terms."""
    active_client = client or get_client()
    prompt = (
        "Convert the following research question into a focused English academic "
        "search query for Semantic Scholar / OpenAlex.\n"
        "Return ONLY 2 to 5 high-precision technical keywords separated by spaces "
        "(keep the exact core subject phrase, avoid generic filler words like "
        "'physics', 'study', 'science', or boolean operators).\n\n"
        f"Research question: {question.strip()}"
    )
    response = _generate_structured(active_client, model, prompt, SearchTermsResponse)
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

    response = _generate_structured(active_client, model, prompt, ArticleAnalysisResponse)
    parsed = ArticleAnalysisResponse.model_validate_json(response.text or "{}")
    if not has_pages:
        for ev in parsed.evidence:
            ev.page = None
    return parsed.model_dump()
