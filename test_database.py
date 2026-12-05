from database import connect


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