import hashlib
import re
from pathlib import Path
import requests
from pypdf import PdfReader

PDF_MAGIC = b"%PDF-"
USER_AGENT = (
    "Mozilla/5.0 (compatible; scigent/0.1.0; +https://github.com/gakira/scigent)"
)


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned[:80] or "article"


def download_pdf(
    pdf_url: str,
    dest_dir: str | Path = "pdfs",
    filename_stem: str | None = None,
    session: requests.Session | None = None,
    timeout: int = 30,
) -> str | None:
    """Download a PDF if valid (%PDF- header) and return its path, or None on failure."""
    if not pdf_url:
        return None

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    url_hash = hashlib.sha256(pdf_url.encode("utf-8")).hexdigest()[:12]
    stem = _safe_stem(filename_stem) if filename_stem else f"paper_{url_hash}"
    dest_path = target_dir / f"{stem}.pdf"

    if dest_path.exists() and dest_path.stat().st_size > 5:
        with dest_path.open("rb") as existing:
            if existing.read(5) == PDF_MAGIC:
                return str(dest_path)

    http = session or requests.Session()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,*/*;q=0.8",
    }

    try:
        with http.get(pdf_url, headers=headers, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            chunks = resp.iter_content(chunk_size=16384)
            first_chunk = next(chunks, b"")
            if not first_chunk.startswith(PDF_MAGIC):
                return None

            tmp_path = dest_path.with_suffix(".pdf.part")
            with tmp_path.open("wb") as out:
                out.write(first_chunk)
                for chunk in chunks:
                    if chunk:
                        out.write(chunk)
            tmp_path.replace(dest_path)
            return str(dest_path)
    except (requests.RequestException, OSError):
        return None


def extract_pdf_pages(
    pdf_path: str | Path, max_pages: int = 30
) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs (1-indexed) from a local PDF."""
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for index, page in enumerate(reader.pages[:max_pages], start=1):
        raw_text = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw_text).strip()
        if cleaned:
            pages.append((index, cleaned))
    return pages


def format_pages_for_prompt(
    pages: list[tuple[int, str]], max_chars: int = 60_000
) -> str:
    """Format extracted PDF pages with explicit [Page N] markers for grounded citations."""
    sections: list[str] = []
    total_chars = 0
    for page_num, text in pages:
        block = f"[Page {page_num}]\n{text}"
        if total_chars + len(block) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 200:
                sections.append(block[:remaining] + "\n...[truncated]")
            break
        sections.append(block)
        total_chars += len(block) + 2
    return "\n\n".join(sections)
