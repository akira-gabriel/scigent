import re
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id               INTEGER PRIMARY KEY,
    s2_id            TEXT UNIQUE,
    doi              TEXT UNIQUE,
    arxiv_id         TEXT,
    pmid             TEXT,
    url              TEXT,
    title            TEXT NOT NULL,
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
"""


def connect(path="scigent.db"):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection

def normalize_title(title):
    lowercase_title = title.lower()
    without_ponctuation = re.sub(r"[^\w\s]", " ", lowercase_title)
    words = without_ponctuation.split()
    return " ".join(words)

def find_article(connection, article):
    s2_id = article.get("s2_id")
    doi = article.get("doi")
    title = article.get("title")
    year = article.get("year")

    row = connection.execute(
        "SELECT id FROM questions WHERE text = ?", (text,)
    ).fetchone()

    if row:
        return row[0]

if __name__ == "__main__":
    connect().close()
    print("scigent.db ready")