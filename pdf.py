import hashlib
import logging
import re
import time
from pathlib import Path
import requests
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

PDF_MAGIC = b"%PDF-"
MAX_PDF_BYTES = 35 * 1024 * 1024  # 35 MB cap per paper
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^\w.-]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned[:80] or "article"


def question_folder_name(question: str) -> str:
    """Sanitize a research question into a clean directory name inside pdfs/."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", question.strip())
    cleaned = " ".join(cleaned.split()).strip(" .")
    return cleaned[:100] or "pergunta"


def download_pdf(
    pdf_url: str,
    dest_dir: str | Path = "pdfs",
    filename_stem: str | None = None,
    session: requests.Session | None = None,
    timeout: int | tuple[float, float] = (5.0, 8.0),
    max_download_seconds: float = 15.0,
) -> str | None:
    """Download a PDF with strict socket + wall-clock deadlines; return path or None."""
    if not pdf_url:
        return None

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    url_hash = hashlib.sha256(pdf_url.encode("utf-8")).hexdigest()[:12]
    stem = _safe_stem(filename_stem) if filename_stem else f"paper_{url_hash}"
    dest_path = target_dir / f"{stem}.pdf"

    if dest_path.exists() and dest_path.stat().st_size > 5:
        with dest_path.open("rb") as existing:
            if PDF_MAGIC in existing.read(1024):
                return str(dest_path)

    http = session or requests.Session()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,*/*;q=0.8",
    }

    tmp_path = dest_path.with_suffix(".pdf.part")
    started = time.monotonic()
    try:
        with http.get(
            pdf_url, headers=headers, stream=True, timeout=timeout, allow_redirects=True
        ) as resp:
            resp.raise_for_status()
            resp_headers = getattr(resp, "headers", None) or {}
            content_len = resp_headers.get("Content-Length")
            if content_len and content_len.isdigit() and int(content_len) > MAX_PDF_BYTES:
                return None

            chunks = resp.iter_content(chunk_size=32768)
            first_chunk = next(chunks, b"")
            if PDF_MAGIC not in first_chunk[:1024]:
                return None

            written = len(first_chunk)
            with tmp_path.open("wb") as out:
                out.write(first_chunk)
                for chunk in chunks:
                    if time.monotonic() - started > max_download_seconds:
                        return None
                    if chunk:
                        written += len(chunk)
                        if written > MAX_PDF_BYTES:
                            return None
                        out.write(chunk)

            tmp_path.replace(dest_path)
            return str(dest_path)
    except (requests.RequestException, OSError):
        return None
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def download_any_pdf(
    pdf_urls: list[str],
    dest_dir: str | Path = "pdfs",
    filename_stem: str | None = None,
    session: requests.Session | None = None,
    timeout: int | tuple[float, float] = (5.0, 8.0),
    max_download_seconds: float = 15.0,
) -> tuple[str | None, str | None]:
    """Try candidate PDF URLs in order until one succeeds; return (pdf_path, used_url)."""
    seen: set[str] = set()
    for url in pdf_urls[:3]:
        if not url or url in seen:
            continue
        seen.add(url)
        saved = download_pdf(
            url,
            dest_dir=dest_dir,
            filename_stem=filename_stem,
            session=session,
            timeout=timeout,
            max_download_seconds=max_download_seconds,
        )
        if saved:
            return saved, url
    return None, None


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
