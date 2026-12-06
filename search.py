import os
import time
import requests

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = (
    "paperId,externalIds,url,title,abstract,year,venue,publicationTypes,openAccessPdf"
)
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
USER_AGENT = "scigent/0.1.0 (https://github.com/gakira/scigent)"


def _parse_s2_paper(paper: dict) -> dict | None:
    title = (paper.get("title") or "").strip()
    if not title:
        return None

    ext_ids = paper.get("externalIds") or {}
    doi = ext_ids.get("DOI")
    arxiv_id = ext_ids.get("ArXiv")
    pmid = ext_ids.get("PubMed")
    if pmid is not None:
        pmid = str(pmid)

    oa_pdf = paper.get("openAccessPdf") or {}
    pdf_url = oa_pdf.get("url")
    if not pdf_url and arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    pub_types = paper.get("publicationTypes") or []
    publication_type = ", ".join(pub_types) if isinstance(pub_types, list) and pub_types else None

    return {
        "s2_id": paper.get("paperId"),
        "doi": doi,
        "arxiv_id": arxiv_id,
        "pmid": pmid,
        "url": paper.get("url"),
        "title": title,
        "abstract": paper.get("abstract"),
        "year": paper.get("year"),
        "venue": paper.get("venue") or None,
        "publication_type": publication_type,
        "pdf_url": pdf_url,
    }


def _reconstruct_openalex_abstract(inverted_index: dict | None) -> str | None:
    if not inverted_index:
        return None
    positions: list[tuple[int, str]] = []
    for word, indices in inverted_index.items():
        for idx in indices:
            positions.append((idx, word))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def _parse_openalex_work(work: dict) -> dict | None:
    title = (work.get("display_name") or work.get("title") or "").strip()
    if not title:
        return None

    ids = work.get("ids") or {}
    raw_doi = work.get("doi") or ids.get("doi")
    doi = raw_doi.replace("https://doi.org/", "").strip() if raw_doi else None

    raw_pmid = ids.get("pmid")
    pmid = raw_pmid.replace("https://pubmed.ncbi.nlm.nih.gov/", "").strip("/") if raw_pmid else None

    best_oa = work.get("best_oa_location") or {}
    open_access = work.get("open_access") or {}
    pdf_url = best_oa.get("pdf_url") or open_access.get("oa_url")

    primary_loc = work.get("primary_location") or {}
    source = primary_loc.get("source") or {}
    venue = source.get("display_name")

    return {
        "s2_id": None,
        "doi": doi,
        "arxiv_id": None,
        "pmid": pmid,
        "url": primary_loc.get("landing_page_url") or work.get("id"),
        "title": title,
        "abstract": _reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
        "year": work.get("publication_year"),
        "venue": venue,
        "publication_type": work.get("type"),
        "pdf_url": pdf_url,
    }


def search_semantic_scholar(
    query: str,
    limit: int = 5,
    api_key: str | None = None,
    session: requests.Session | None = None,
    max_retries: int = 2,
) -> list[dict]:
    http = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}
    resolved_key = api_key if api_key is not None else os.environ.get("S2_API_KEY")
    if resolved_key:
        headers["x-api-key"] = resolved_key

    params = {
        "query": query,
        "limit": max(1, min(limit, 100)),
        "fields": S2_FIELDS,
    }

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = http.get(
                S2_SEARCH_URL, params=params, headers=headers, timeout=20
            )
            if response.status_code == 429 and attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            payload = response.json()
            papers = []
            for item in payload.get("data") or []:
                parsed = _parse_s2_paper(item)
                if parsed:
                    papers.append(parsed)
            return papers
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Semantic Scholar search failed: {last_error}") from last_error


def search_openalex(
    query: str,
    limit: int = 5,
    session: requests.Session | None = None,
) -> list[dict]:
    http = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}
    params = {
        "search": query,
        "per-page": max(1, min(limit, 100)),
    }
    response = http.get(OPENALEX_WORKS_URL, params=params, headers=headers, timeout=20)
    response.raise_for_status()
    payload = response.json()
    papers = []
    for item in payload.get("results") or []:
        parsed = _parse_openalex_work(item)
        if parsed:
            papers.append(parsed)
    return papers


def search_articles(
    query: str,
    limit: int = 5,
    session: requests.Session | None = None,
    fallback_to_openalex: bool = True,
) -> list[dict]:
    """Search Semantic Scholar first, falling back to OpenAlex on rate-limit/network errors."""
    try:
        return search_semantic_scholar(query, limit=limit, session=session)
    except RuntimeError:
        if not fallback_to_openalex:
            raise
        return search_openalex(query, limit=limit, session=session)
