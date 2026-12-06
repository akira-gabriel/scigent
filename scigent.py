import argparse
import json
import shutil
import sys
from pathlib import Path

from ai import DEFAULT_MODEL, analyze_article, generate_search_terms, get_client
from database import (
    ANALYSIS_FIELDS,
    clear_question_articles,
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
from pdf import _safe_stem, download_any_pdf, extract_pdf_pages, question_folder_name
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
        help="número máximo de artigos analisados (padrão: 5)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"modelo Gemini para busca/análise (padrão: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="chave da API Gemini (sobrescreve .env e GEMINI_API_KEY)",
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


def format_report(
    question: str,
    search_terms: str,
    results: list[dict],
    question_pdf_dir: str | None = None,
) -> str:
    pdf_count = sum(1 for r in results if r["article"].get("pdf_path"))
    lines = [
        f"Pergunta: {question}",
        f"Termos:   {search_terms}",
    ]
    if question_pdf_dir:
        lines.append(f"Pasta:    {question_pdf_dir}")
    lines.extend(
        [
            f"Artigos:  {len(results)} ({pdf_count} com PDF completo)",
            "=" * 72,
        ]
    )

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

        populated_fields = [f for f in ANALYSIS_FIELDS if analysis.get(f)]
        if not populated_fields:
            lines.append(
                f"    Análise ({analysis['ai_model']}): Sem dados relevantes para a pergunta neste texto."
            )
            continue

        lines.append(f"    Análise ({analysis['ai_model']}):")
        for field in populated_fields:
            lines.append(f"      - {field.capitalize()}: {analysis[field]}")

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
    api_key: str | None = None,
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
                client = get_client(api_key=api_key)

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
        question_pdf_dir = Path(pdf_dir) / question_folder_name(question)
        question_pdf_dir.mkdir(parents=True, exist_ok=True)

        # Fetch a larger candidate pool so we can fill `limit` slots with downloadable PDFs
        pool_size = min(max(limit * 4, 15), 50)
        log(f"Buscando artigos para: {search_terms!r} (meta: {limit} PDFs)...")
        candidates = search_articles(
            search_terms, limit=pool_size, session=http_session
        )

        selected_with_pdf: list[dict] = []
        fallback_with_abstract: list[dict] = []
        seen_article_ids: set[int] = set()

        for paper in candidates:
            if len(selected_with_pdf) >= limit:
                break

            article_id = upsert_article(connection, paper)
            if article_id in seen_article_ids:
                continue
            seen_article_ids.add(article_id)

            stored = get_article(connection, article_id)
            if not stored:
                continue

            stem = f"{_safe_stem(stored['title'])[:70]}_{article_id}"
            target_pdf = question_pdf_dir / f"{stem}.pdf"
            existing_pdf = Path(stored["pdf_path"]) if stored.get("pdf_path") else None

            has_local_pdf = False
            if target_pdf.exists() and target_pdf.stat().st_size > 5:
                if stored.get("pdf_path") != str(target_pdf):
                    update_article_pdf_path(connection, article_id, str(target_pdf))
                    stored["pdf_path"] = str(target_pdf)
                has_local_pdf = True
            elif existing_pdf and existing_pdf.exists():
                if existing_pdf.parent.resolve() == question_pdf_dir.resolve():
                    has_local_pdf = True
                else:
                    shutil.copy2(existing_pdf, target_pdf)
                    update_article_pdf_path(connection, article_id, str(target_pdf))
                    stored["pdf_path"] = str(target_pdf)
                    has_local_pdf = True

            if not has_local_pdf:
                candidate_urls: list[str] = list(paper.get("pdf_urls") or [])
                if stored.get("pdf_url") and stored["pdf_url"] not in candidate_urls:
                    candidate_urls.append(stored["pdf_url"])

                if candidate_urls:
                    log(
                        f"[PDF {len(selected_with_pdf) + 1}/{limit}] "
                        f"Tentando baixar: {stored['title'][:58]}..."
                    )
                    downloaded, winning_url = download_any_pdf(
                        candidate_urls,
                        dest_dir=question_pdf_dir,
                        filename_stem=stem,
                        session=http_session,
                    )
                    if downloaded:
                        update_article_pdf_path(
                            connection, article_id, downloaded, pdf_url=winning_url
                        )
                        stored["pdf_path"] = downloaded
                        if winning_url:
                            stored["pdf_url"] = winning_url
                        has_local_pdf = True

            if has_local_pdf:
                selected_with_pdf.append(stored)
            elif (stored.get("abstract") or "").strip():
                fallback_with_abstract.append(stored)

        chosen = list(selected_with_pdf)
        if len(chosen) < limit:
            needed = limit - len(chosen)
            chosen.extend(fallback_with_abstract[:needed])

        clear_question_articles(connection, question_id)
        for position, stored in enumerate(chosen, start=1):
            article_id = stored["id"]
            link_question_article(connection, question_id, article_id, position)

            if no_ai:
                continue

            existing = None if reanalyze else find_analysis(connection, article_id, model)
            if existing is not None:
                log(
                    f"[{position}/{len(chosen)}] Reutilizando análise existente: "
                    f"{stored['title'][:58]}"
                )
                continue

            if client is None:
                client = get_client(api_key=api_key)

            pages = None
            if stored.get("pdf_path") and Path(stored["pdf_path"]).exists():
                try:
                    pages = extract_pdf_pages(stored["pdf_path"])
                except Exception:
                    pages = None

            log(
                f"[{position}/{len(chosen)}] Analisando com {model}: "
                f"{stored['title'][:58]}..."
            )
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
            "pdf_dir": str(question_pdf_dir),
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
            api_key=args.api_key,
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
                report_data.get("pdf_dir"),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
