import sqlite3
import pytest

from database import (
    connect,
    find_analysis,
    find_article,
    get_question_results,
    link_question_article,
    normalize_title,
    save_analysis,
    update_article_pdf_path,
    upsert_article,
    upsert_question,
)


def test_creates_all_tables():
    connection = connect(":memory:")
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    table_names = {name for (name,) in rows}
    assert table_names == {
        "articles",
        "questions",
        "question_articles",
        "analyses",
        "evidence",
    }


def test_normalize_title():
    assert normalize_title("  Solar   Cells: A Review. ") == "solar cells a review"
    assert normalize_title("Células Fotovoltaicas!") == "células fotovoltaicas"


def test_find_article():
    connection = connect(":memory:")
    connection.execute(
        "INSERT INTO articles (id, s2_id, doi, title, year) VALUES (?, ?, ?, ?, ?)",
        (1, "abc", "10.1000/xyz", "Solar Cells: A Review", 2024),
    )
    assert find_article(connection, {"s2_id": "abc", "title": "Other"}) == 1
    assert find_article(connection, {"doi": "10.1000/XYZ", "title": "Other"}) == 1
    assert find_article(connection, {"title": "solar cells - a review", "year": 2024}) == 1
    assert find_article(connection, {"title": "Solar Cells: A Review", "year": 2020}) is None
    assert find_article(connection, {"title": "Solar Cells: A Review"}) is None


def test_upsert_article_deduplicates_and_enriches():
    connection = connect(":memory:")
    first_id = upsert_article(
        connection,
        {
            "title": "Perovskite Solar Cells: Efficiency!",
            "year": 2025,
            "doi": "10.1038/s41586-025-00001-1",
        },
    )
    second_id = upsert_article(
        connection,
        {
            "s2_id": "s2_999",
            "title": "perovskite solar cells efficiency",
            "year": 2025,
            "abstract": "High efficiency achieved.",
            "pdf_url": "https://example.org/paper.pdf",
        },
    )
    assert first_id == second_id

    update_article_pdf_path(connection, first_id, "pdfs/s2_999.pdf")
    row = connection.execute(
        "SELECT s2_id, doi, normalized_title, abstract, pdf_path FROM articles WHERE id = ?",
        (first_id,),
    ).fetchone()
    assert row == (
        "s2_999",
        "10.1038/s41586-025-00001-1",
        "perovskite solar cells efficiency",
        "High efficiency achieved.",
        "pdfs/s2_999.pdf",
    )


def test_migration_adds_normalized_title(tmp_path):
    db_file = tmp_path / "legacy.db"
    raw = sqlite3.connect(db_file)
    raw.execute(
        "CREATE TABLE articles (id INTEGER PRIMARY KEY, s2_id TEXT UNIQUE, doi TEXT UNIQUE, title TEXT NOT NULL, year INTEGER)"
    )
    raw.execute(
        "INSERT INTO articles (id, title, year) VALUES (1, 'Legacy Title: Part 1!', 2022)"
    )
    raw.commit()
    raw.close()

    conn = connect(str(db_file))
    found = find_article(conn, {"title": "legacy title part 1", "year": 2022})
    assert found == 1
    conn.close()


def test_question_analysis_and_results_flow():
    connection = connect(":memory:")
    q_id = upsert_question(connection, "Como funcionam células solares?", "solar cells review")
    assert upsert_question(connection, "Como funcionam células solares?", "perovskite solar cells") == q_id

    art_id = upsert_article(
        connection,
        {"s2_id": "p1", "title": "Solar Review", "year": 2024, "abstract": "Test abstract."},
    )
    link_question_article(connection, q_id, art_id, position=1)

    analysis_id = save_analysis(
        connection,
        art_id,
        "gemini-3.5-flash-lite",
        {
            "methodology": "Revisão sistemática",
            "sample": "42 estudos",
            "variables": "Eficiência de conversão",
            "results": "Aumento de 25%",
            "limitations": "Estabilidade térmica",
            "conclusion": "Promissor para escala comercial",
            "evidence": [
                {"field": "results", "excerpt": "Efficiency increased to 25%.", "page": 3},
                {"field": "invalid_field", "excerpt": "Ignored invalid field", "page": 1},
            ],
        },
    )
    assert analysis_id > 0

    saved = find_analysis(connection, art_id, "gemini-3.5-flash-lite")
    assert saved is not None
    assert saved["results"] == "Aumento de 25%"
    assert saved["evidence"] == [
        {"field": "results", "excerpt": "Efficiency increased to 25%.", "page": 3}
    ]

    results = get_question_results(connection, q_id, ai_model="gemini-3.5-flash-lite")
    assert len(results) == 1
    assert results[0]["position"] == 1
    assert results[0]["article"]["title"] == "Solar Review"
    assert results[0]["analysis"]["conclusion"] == "Promissor para escala comercial"
