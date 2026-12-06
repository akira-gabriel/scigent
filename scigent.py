import argparse
import json
import sys
from pathlib import Path

from ai import DEFAULT_MODEL, analyze_article, generate_search_terms, get_client
from database import (
    ANALYSIS_FIELDS,
    connect,
    find_analysis,
    get_article,
    get_question_results,
    link_question_article,
    save_analysis,
    update_article_pdf_path,
    upsert_article,
    upsert_question,
)
from pdf import download_pdf, extract_pdf_pages
from search import search_articles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scigent",
        description="Busca artigos científicos e extrai análises estruturadas com evidências.",
    )
    parser.add_argument("question", help="pergunta de pesquisa")
    parser.add_argument("--terms", help="termos em inglês (pula a IA)")
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=5,
        help="número máximo de artigos buscados (padrão: 5)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"modelo Gemini para busca/análise (padrão: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--db",
        default="scigent.db",
        help="caminho do banco SQLite (padrão: scigent.db)",
    )
    parser.add_argument(
        "--pdf-dir",
        default="pdfs",
        help="diretório para salvar PDFs baixados (padrão: pdfs)",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="executa apenas busca e download de PDFs, sem chamadas ao Gemini",
    )
    parser.add_argument(
        "--reanalyze",
        action="store_true",
        help="reexecuta a análise de IA mesmo se já existir no banco",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="exibe o resultado final em formato JSON",
    )
    return parser


def format_report(question: str, search_terms: str, results: list[dict]) -> str:
    lines = [
        f"Pergunta: {question}",
        f"Termos:   {search_terms}",
        f"Artigos:  {len(results)}",
        "=" * 72,
    ]

    for item in results:
        pos = item["position"]
        art = item["article"]
        analysis = item["analysis"]

        year_str = str(art.get("year") or "s/d")
        venue_str = f" — {art['venue']}" if art.get("venue") else ""
        lines.append(f"\n[{pos}] {art['title']} ({year_str}){venue_str}")

        if art.get("doi"):
            lines.append(f"    DOI: https://doi.org/{art['doi']}")
        elif art.get("url"):
            lines.append(f"    URL: {art['url']}")

        if art.get("pdf_path"):
            lines.append(f"    PDF: {art['pdf_path']}")
        elif art.get("abstract"):
            lines.append("    Fonte: Resumo (PDF aberto indisponível)")
        else:
            lines.append("    Fonte: Sem texto completo ou resumo disponível")

        if not analysis:
            continue

        lines.append(f"    Análise ({analysis['ai_model']}):")
        for field in ANALYSIS_FIELDS:
            value = analysis.get(field)
            if value:
                lines.append(f"      - {field.capitalize()}: {value}")

        evidence = analysis.get("evidence") or []
        if evidence:
            lines.append("    Evidências:")
            for ev in evidence:
                loc = f"p. {ev['page']}" if ev.get("page") is not None else "abstract"
                lines.append(
                    f'      * [{ev["field"]}, {loc}] "{ev["excerpt"]}"'
                )

    return "\n".join(lines)


def run_pipeline(
    question: str,
    terms: str | None = None,
    limit: int = 5,
    model: str = DEFAULT_MODEL,
    db_path: str = "scigent.db",
    pdf_dir: str = "pdfs",
    no_ai: bool = False,
    reanalyze: bool = False,
    ai_client=None,
    http_session=None,
    quiet: bool = False,
) -> dict:
    def log(msg: str) -> None:
        if not quiet:
            print(msg, file=sys.stderr)

    connection = connect(db_path)
    try:
        client = ai_client
        if not no_ai and client is None:
            if not terms:
                client = get_client()

        if terms:
            search_terms = terms.strip()
        elif no_ai:
            search_terms = question.strip()
        else:
            log(f"Gerando termos de busca em inglês ({model})...")
            search_terms = generate_search_terms(
                question, model=model, client=client
            )

        question_id = upsert_question(connection, question, search_terms)

        log(f"Buscando até {limit} artigos para: {search_terms!r}...")
        papers = search_articles(
            search_terms, limit=limit, session=http_session
        )

        for position, paper in enumerate(papers, start=1):
            article_id = upsert_article(connection, paper)
            link_question_article(connection, question_id, article_id, position)
            stored = get_article(connection, article_id)
            if not stored:
                continue

            pdf_path = stored.get("pdf_path")
            if (not pdf_path or not Path(pdf_path).exists()) and stored.get("pdf_url"):
                stem = stored.get("s2_id") or f"article_{article_id}"
                log(f"[{position}/{len(papers)}] Baixando PDF: {stored['title'][:60]}...")
                downloaded = download_pdf(
                    stored["pdf_url"],
                    dest_dir=pdf_dir,
                    filename_stem=stem,
                    session=http_session,
                )
                if downloaded:
                    update_article_pdf_path(connection, article_id, downloaded)
                    stored["pdf_path"] = downloaded

            if no_ai:
                continue

            existing = None if reanalyze else find_analysis(connection, article_id, model)
            if existing is not None:
                log(f"[{position}/{len(papers)}] Reutilizando análise existente: {stored['title'][:60]}")
                continue

            if client is None:
                client = get_client()

            pages = None
            if stored.get("pdf_path") and Path(stored["pdf_path"]).exists():
                try:
                    pages = extract_pdf_pages(stored["pdf_path"])
                except Exception:
                    pages = None

            log(f"[{position}/{len(papers)}] Analisando com {model}: {stored['title'][:60]}...")
            analysis_data = analyze_article(
                question,
                stored,
                pages=pages,
                model=model,
                client=client,
            )
            save_analysis(connection, article_id, model, analysis_data)

        results = get_question_results(
            connection,
            question_id,
            ai_model=None if no_ai else model,
        )
        return {
            "question_id": question_id,
            "question": question,
            "search_terms": search_terms,
            "results": results,
        }
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report_data = run_pipeline(
            question=args.question,
            terms=args.terms,
            limit=args.limit,
            model=args.model,
            db_path=args.db,
            pdf_dir=args.pdf_dir,
            no_ai=args.no_ai,
            reanalyze=args.reanalyze,
            quiet=args.as_json,
        )
    except RuntimeError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(report_data, ensure_ascii=False, indent=2))
    else:
        print(
            format_report(
                report_data["question"],
                report_data["search_terms"],
                report_data["results"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
