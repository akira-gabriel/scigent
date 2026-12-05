from database import connect, find_article, normalize_title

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