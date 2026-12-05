from database import connect, normalize_title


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