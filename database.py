import re
import sqlite3

ANALYSIS_FIELDS = (
    "methodology",
    "sample",
    "variables",
    "results",
    "limitations",
    "conclusion",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id               INTEGER PRIMARY KEY,
    s2_id            TEXT UNIQUE,
    doi              TEXT UNIQUE COLLATE NOCASE,
    arxiv_id         TEXT,
    pmid             TEXT,
    url              TEXT,
    title            TEXT NOT NULL,
    normalized_title TEXT,
    abstract         TEXT,
    year             INTEGER,
    venue            TEXT,
    publication_type TEXT,
    pdf_url          TEXT,
    pdf_path         TEXT
);

CREATE TABLE IF NOT EXISTS questions (
    id           INTEGER PRIMARY KEY,
    text         TEXT NOT NULL UNIQUE,
    search_terms TEXT NOT NULL,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS question_articles (
    question_id INTEGER NOT NULL REFERENCES questions(id),
    article_id  INTEGER NOT NULL REFERENCES articles(id),
    position    INTEGER NOT NULL,
    PRIMARY KEY (question_id, article_id)
);

CREATE TABLE IF NOT EXISTS analyses (
    id          INTEGER PRIMARY KEY,
    article_id  INTEGER NOT NULL REFERENCES articles(id),
    ai_model    TEXT NOT NULL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
    methodology TEXT,
    sample      TEXT,
    variables   TEXT,
    results     TEXT,
    limitations TEXT,
    conclusion  TEXT
);

CREATE TABLE IF NOT EXISTS evidence (
    id          INTEGER PRIMARY KEY,
    analysis_id INTEGER NOT NULL REFERENCES analyses(id),
    field       TEXT NOT NULL CHECK (field IN
        ('methodology','sample','variables','results','limitations','conclusion')),
    excerpt     TEXT NOT NULL,
    page        INTEGER
);

CREATE INDEX IF NOT EXISTS idx_articles_norm_title_year
    ON articles (normalized_title, year);
CREATE INDEX IF NOT EXISTS idx_articles_year
    ON articles (year);
CREATE INDEX IF NOT EXISTS idx_analyses_article_model
    ON analyses (article_id, ai_model);
CREATE INDEX IF NOT EXISTS idx_evidence_analysis
    ON evidence (analysis_id);
"""


def _ensure_migrations(connection: sqlite3.Connection) -> None:
    columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(articles)").fetchall()
    }
    if columns and "normalized_title" not in columns:
        connection.execute("ALTER TABLE articles ADD COLUMN normalized_title TEXT")
        rows = connection.execute("SELECT id, title FROM articles").fetchall()
        for article_id, title in rows:
            if title:
                connection.execute(
                    "UPDATE articles SET normalized_title = ? WHERE id = ?",
                    (normalize_title(title), article_id),
                )
        connection.commit()


def connect(path: str = "scigent.db") -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    _ensure_migrations(connection)
    connection.executescript(SCHEMA)
    return connection


def normalize_title(title: str) -> str:
    lowercase_title = title.lower()
    without_punctuation = re.sub(r"[^\w\s]", " ", lowercase_title)
    words = without_punctuation.split()
    return " ".join(words)


def find_article(connection: sqlite3.Connection, article: dict) -> int | None:
    s2_id = article.get("s2_id")
    if s2_id:
        row = connection.execute(
            "SELECT id FROM articles WHERE s2_id = ?", (s2_id,)
        ).fetchone()
        if row:
            return row[0]

    doi = article.get("doi")
    if doi:
        row = connection.execute(
            "SELECT id FROM articles WHERE LOWER(doi) = LOWER(?)", (doi.strip(),)
        ).fetchone()
        if row:
            return row[0]

    title = article.get("title")
    year = article.get("year")
    if title and year is not None:
        norm_title = normalize_title(title)
        row = connection.execute(
            "SELECT id FROM articles WHERE normalized_title = ? AND year = ?",
            (norm_title, year),
        ).fetchone()
        if row:
            return row[0]

        # Fallback for rows inserted manually without normalized_title populated
        rows = connection.execute(
            "SELECT id, title FROM articles WHERE normalized_title IS NULL AND year = ?",
            (year,),
        ).fetchall()
        for article_id, existing_title in rows:
            if existing_title and normalize_title(existing_title) == norm_title:
                return article_id

    return None


def upsert_article(connection: sqlite3.Connection, article: dict) -> int:
    title = article.get("title")
    if not title or not title.strip():
        raise ValueError("Article 'title' is required.")

    clean_doi = article.get("doi").strip() if article.get("doi") else None
    norm_title = normalize_title(title)
    existing_id = find_article(connection, article)

    if existing_id is not None:
        connection.execute(
            """
            UPDATE articles
            SET s2_id            = COALESCE(s2_id, ?),
                doi              = COALESCE(doi, ?),
                arxiv_id         = COALESCE(arxiv_id, ?),
                pmid             = COALESCE(pmid, ?),
                url              = COALESCE(url, ?),
                normalized_title = COALESCE(normalized_title, ?),
                abstract         = COALESCE(abstract, ?),
                year             = COALESCE(year, ?),
                venue            = COALESCE(venue, ?),
                publication_type = COALESCE(publication_type, ?),
                pdf_url          = COALESCE(pdf_url, ?),
                pdf_path         = COALESCE(pdf_path, ?)
            WHERE id = ?
            """,
            (
                article.get("s2_id"),
                clean_doi,
                article.get("arxiv_id"),
                article.get("pmid"),
                article.get("url"),
                norm_title,
                article.get("abstract"),
                article.get("year"),
                article.get("venue"),
                article.get("publication_type"),
                article.get("pdf_url"),
                article.get("pdf_path"),
                existing_id,
            ),
        )
        connection.commit()
        return existing_id

    cursor = connection.execute(
        """
        INSERT INTO articles (
            s2_id, doi, arxiv_id, pmid, url, title, normalized_title,
            abstract, year, venue, publication_type, pdf_url, pdf_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            article.get("s2_id"),
            clean_doi,
            article.get("arxiv_id"),
            article.get("pmid"),
            article.get("url"),
            title.strip(),
            norm_title,
            article.get("abstract"),
            article.get("year"),
            article.get("venue"),
            article.get("publication_type"),
            article.get("pdf_url"),
            article.get("pdf_path"),
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def update_article_pdf_path(
    connection: sqlite3.Connection,
    article_id: int,
    pdf_path: str,
    pdf_url: str | None = None,
) -> None:
    if pdf_url:
        connection.execute(
            "UPDATE articles SET pdf_path = ?, pdf_url = ? WHERE id = ?",
            (pdf_path, pdf_url, article_id),
        )
    else:
        connection.execute(
            "UPDATE articles SET pdf_path = ? WHERE id = ?",
            (pdf_path, article_id),
        )
    connection.commit()


def get_article(connection: sqlite3.Connection, article_id: int) -> dict | None:
    cursor = connection.execute(
        """
        SELECT id, s2_id, doi, arxiv_id, pmid, url, title, abstract,
               year, venue, publication_type, pdf_url, pdf_path
        FROM articles
        WHERE id = ?
        """,
        (article_id,),
    )
    row = cursor.fetchone()
    if not row:
        return None
    keys = [col[0] for col in cursor.description]
    return dict(zip(keys, row))


def upsert_question(
    connection: sqlite3.Connection, text: str, search_terms: str
) -> int:
    clean_text = text.strip()
    clean_terms = search_terms.strip()
    row = connection.execute(
        "SELECT id FROM questions WHERE text = ?", (clean_text,)
    ).fetchone()
    if row:
        question_id = int(row[0])
        connection.execute(
            "UPDATE questions SET search_terms = ? WHERE id = ?",
            (clean_terms, question_id),
        )
        connection.commit()
        return question_id

    cursor = connection.execute(
        "INSERT INTO questions (text, search_terms) VALUES (?, ?)",
        (clean_text, clean_terms),
    )
    connection.commit()
    return int(cursor.lastrowid)


def clear_question_articles(connection: sqlite3.Connection, question_id: int) -> None:
    connection.execute(
        "DELETE FROM question_articles WHERE question_id = ?",
        (question_id,),
    )
    connection.commit()


def link_question_article(
    connection: sqlite3.Connection, question_id: int, article_id: int, position: int
) -> None:
    connection.execute(
        """
        INSERT INTO question_articles (question_id, article_id, position)
        VALUES (?, ?, ?)
        ON CONFLICT(question_id, article_id)
        DO UPDATE SET position = excluded.position
        """,
        (question_id, article_id, position),
    )
    connection.commit()


def find_analysis(
    connection: sqlite3.Connection, article_id: int, ai_model: str
) -> dict | None:
    cursor = connection.execute(
        """
        SELECT id, article_id, ai_model, created_at,
               methodology, sample, variables, results, limitations, conclusion
        FROM analyses
        WHERE article_id = ? AND ai_model = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (article_id, ai_model),
    )
    row = cursor.fetchone()
    if not row:
        return None

    keys = [col[0] for col in cursor.description]
    analysis = dict(zip(keys, row))
    ev_rows = connection.execute(
        """
        SELECT field, excerpt, page
        FROM evidence
        WHERE analysis_id = ?
        ORDER BY id ASC
        """,
        (analysis["id"],),
    ).fetchall()
    analysis["evidence"] = [
        {"field": field, "excerpt": excerpt, "page": page}
        for field, excerpt, page in ev_rows
    ]
    return analysis


def save_analysis(
    connection: sqlite3.Connection,
    article_id: int,
    ai_model: str,
    analysis: dict,
) -> int:
    cursor = connection.execute(
        """
        INSERT INTO analyses (
            article_id, ai_model, methodology, sample,
            variables, results, limitations, conclusion
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            article_id,
            ai_model,
            analysis.get("methodology"),
            analysis.get("sample"),
            analysis.get("variables"),
            analysis.get("results"),
            analysis.get("limitations"),
            analysis.get("conclusion"),
        ),
    )
    analysis_id = int(cursor.lastrowid)

    for item in analysis.get("evidence") or []:
        field = item.get("field")
        excerpt = (item.get("excerpt") or "").strip()
        if field in ANALYSIS_FIELDS and excerpt:
            connection.execute(
                """
                INSERT INTO evidence (analysis_id, field, excerpt, page)
                VALUES (?, ?, ?, ?)
                """,
                (analysis_id, field, excerpt, item.get("page")),
            )

    connection.commit()
    return analysis_id


def get_question_results(
    connection: sqlite3.Connection, question_id: int, ai_model: str | None = None
) -> list[dict]:
    rows = connection.execute(
        """
        SELECT qa.position, a.id
        FROM question_articles qa
        JOIN articles a ON a.id = qa.article_id
        WHERE qa.question_id = ?
        ORDER BY qa.position ASC
        """,
        (question_id,),
    ).fetchall()

    results = []
    for position, article_id in rows:
        article = get_article(connection, article_id)
        if not article:
            continue
        analysis = None
        if ai_model:
            analysis = find_analysis(connection, article_id, ai_model)
        if analysis is None:
            cursor = connection.execute(
                "SELECT ai_model FROM analyses WHERE article_id = ? ORDER BY id DESC LIMIT 1",
                (article_id,),
            ).fetchone()
            if cursor:
                analysis = find_analysis(connection, article_id, cursor[0])
        results.append(
            {
                "position": position,
                "article": article,
                "analysis": analysis,
            }
        )
    return results


if __name__ == "__main__":
    connect().close()
    print("scigent.db ready")
