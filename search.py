import os
import re
import time
import requests

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = (
    "paperId,externalIds,url,title,abstract,year,venue,publicationTypes,openAccessPdf"
)
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
USER_AGENT = "scigent/0.1.0 (https://github.com/gakira/scigent)"

PREFERRED_PDF_HOSTS = (
    "arxiv.org",
    "biorxiv.org",
    "medrxiv.org",
    "osf.io",
    "zenodo.org",
    "hal.science",
    "hal.archives-ouvertes.fr",
    "osti.gov",
    "cern.ch",
    "aps.org",
    "iopscience.iop.org",
    "nature.com",
    "plos.org",
    "frontiersin.org",
    "mdpi.com",
    "elifesciences.org",
    "springer.com",
)

BOT_GATED_HOSTS = (
    "pmc.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "europepmc.org",
    "sciencedirect.com",
    "onlinelibrary.wiley.com",
    "tandfonline.com",
)


def normalize_pdf_url(url: str | None) -> str | None:
    if not url:
        return None
    u = url.strip()
    if not u:
        return None

    arxiv_abs = re.match(r"^https?://arxiv\.org/abs/([^\s?#]+)", u, re.IGNORECASE)
    if arxiv_abs:
        aid = arxiv_abs.group(1).removesuffix(".pdf")
        return f"https://arxiv.org/pdf/{aid}.pdf"

    arxiv_pdf = re.match(r"^https?://arxiv\.org/pdf/([^\s?#]+)", u, re.IGNORECASE)
    if arxiv_pdf:
        aid = arxiv_pdf.group(1).removesuffix(".pdf")
        return f"https://arxiv.org/pdf/{aid}.pdf"

    osti_bib = re.match(r"^https?://(?:www\.)?osti\.gov/biblio/(\d+)", u, re.IGNORECASE)
    if osti_bib:
        return f"https://www.osti.gov/servlets/purl/{osti_bib.group(1)}"

    eschol = re.match(
        r"^https?://(?:www\.)?escholarship\.org/uc/item/([A-Za-z0-9]+)",
        u,
        re.IGNORECASE,
    )
    if eschol:
        item_id = eschol.group(1)
        return f"https://escholarship.org/content/qt{item_id}/qt{item_id}.pdf"

    return u


def _score_pdf_url(url: str) -> int:
    lower = url.lower()
    for rank, host in enumerate(PREFERRED_PDF_HOSTS):
        if host in lower:
            return rank
    for gated in BOT_GATED_HOSTS:
        if gated in lower:
            return 200
    if lower.endswith(".pdf") or "/pdf/" in lower:
        return 50
    return 100


def _rank_pdf_urls(candidates: list[str | None]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in candidates:
        norm = normalize_pdf_url(raw)
        if norm and norm not in seen:
            seen.add(norm)
            normalized.append(norm)
    normalized.sort(key=_score_pdf_url)
    return normalized


def _parse_s2_paper(paper: dict) -> dict | None:
    title = " ".join((paper.get("title") or "").split())
    if not title:
        return None

    ext_ids = paper.get("externalIds") or {}
    doi = ext_ids.get("DOI")
    arxiv_id = ext_ids.get("ArXiv")
    pmid = ext_ids.get("PubMed")
    if pmid is not None:
        pmid = str(pmid)

    oa_pdf = paper.get("openAccessPdf") or {}
    raw_candidates = [oa_pdf.get("url")]
    if arxiv_id:
        raw_candidates.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")

    pdf_urls = _rank_pdf_urls(raw_candidates)
    pdf_url = pdf_urls[0] if pdf_urls else None

    pub_types = paper.get("publicationTypes") or []
    publication_type = (
        ", ".join(pub_types) if isinstance(pub_types, list) and pub_types else None
    )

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
        "pdf_urls": pdf_urls,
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


def _extract_arxiv_id_from_urls(urls: list[str | None]) -> str | None:
    for u in urls:
        if not u:
            continue
        m = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+)", u, re.IGNORECASE)
        if m:
            return m.group(1).removesuffix(".pdf")
    return None


def _parse_openalex_work(work: dict) -> dict | None:
    title = " ".join((work.get("display_name") or work.get("title") or "").split())
    if not title:
        return None

    ids = work.get("ids") or {}
    raw_doi = work.get("doi") or ids.get("doi")
    doi = raw_doi.replace("https://doi.org/", "").strip() if raw_doi else None

    raw_pmid = ids.get("pmid")
    pmid = (
        raw_pmid.replace("https://pubmed.ncbi.nlm.nih.gov/", "").strip("/")
        if raw_pmid
        else None
    )

    best_oa = work.get("best_oa_location") or {}
    open_access = work.get("open_access") or {}
    locations = work.get("locations") or []

    raw_pdf_candidates: list[str | None] = [best_oa.get("pdf_url")]
    landing_urls: list[str | None] = [best_oa.get("landing_page_url")]

    for loc in locations:
        if not isinstance(loc, dict):
            continue
        if loc.get("pdf_url"):
            raw_pdf_candidates.append(loc.get("pdf_url"))
        landing = loc.get("landing_page_url")
        if landing:
            landing_urls.append(landing)
            # Known convertible repository landing pages (arXiv, OSTI, eScholarship)
            converted = normalize_pdf_url(landing)
            if converted != landing:
                raw_pdf_candidates.append(converted)

    oa_url = open_access.get("oa_url")
    if oa_url:
        converted_oa = normalize_pdf_url(oa_url)
        if converted_oa != oa_url or oa_url.lower().endswith(".pdf"):
            raw_pdf_candidates.append(converted_oa)
        elif not any(raw_pdf_candidates):
            raw_pdf_candidates.append(oa_url)

    arxiv_id = _extract_arxiv_id_from_urls(raw_pdf_candidates + landing_urls)
    if arxiv_id:
        raw_pdf_candidates.insert(0, f"https://arxiv.org/pdf/{arxiv_id}.pdf")

    if doi and open_access.get("is_oa"):
        lower_doi = doi.lower()
        if lower_doi.startswith("10.1038/"):
            suffix = doi.split("/", 1)[1]
            raw_pdf_candidates.append(f"https://www.nature.com/articles/{suffix}.pdf")

    pdf_urls = _rank_pdf_urls(raw_pdf_candidates)
    pdf_url = pdf_urls[0] if pdf_urls else None

    primary_loc = work.get("primary_location") or {}
    source = primary_loc.get("source") or {}
    venue = source.get("display_name")

    return {
        "s2_id": None,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "pmid": pmid,
        "url": primary_loc.get("landing_page_url") or work.get("id"),
        "title": title,
        "abstract": _reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
        "year": work.get("publication_year"),
        "venue": venue,
        "publication_type": work.get("type"),
        "pdf_url": pdf_url,
        "pdf_urls": pdf_urls,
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
    open_access_only: bool = True,
) -> list[dict]:
    http = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}
    params: dict[str, str | int] = {
        "search": query,
        "per-page": max(1, min(limit, 100)),
    }
    if open_access_only:
        params["filter"] = "open_access.is_oa:true"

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
