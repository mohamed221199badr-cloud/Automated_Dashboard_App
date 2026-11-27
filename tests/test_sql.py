import sqlite3

import pytest

from app.data.sql import ReadOnlyDB, SQLConnectionError, _scrub
from app.security.sql_guard import SQLNotAllowed, validate_select


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "t.db"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE orders(id INTEGER, amount REAL)")
    c.executemany("INSERT INTO orders VALUES (?,?)", [(i, i * 1.5) for i in range(1, 101)])
    c.commit()
    c.close()
    d = ReadOnlyDB(f"sqlite:///{p}", max_rows=10)
    yield d, p
    d.close()


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders", "DELETE FROM orders", "UPDATE orders SET amount=0", "INSERT INTO orders VALUES (1,1)",
    "SELECT 1; DROP TABLE orders", "PRAGMA writable_schema=1", "ATTACH DATABASE 'x' AS x",
    "SELECT load_extension('x')", "WITH a AS (SELECT 1) INSERT INTO orders SELECT 1,1", "CREATE TABLE x(a)",
    "ALTER TABLE orders ADD c", "", "   ;  ", "VACUUM", "SELECT pg_sleep(100)",
])
def test_guard_blocks(sql):
    with pytest.raises(SQLNotAllowed):
        validate_select(sql)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM orders", "select id from orders where amount > 5 order by id desc limit 3;",
    "WITH t AS (SELECT id FROM orders) SELECT * FROM t", "SELECT a.id FROM orders a JOIN orders b ON a.id=b.id",
    "SELECT id FROM orders UNION SELECT id FROM orders",
])
def test_guard_allows(sql):
    assert validate_select(sql)


def test_unsupported_dialect():
    with pytest.raises(SQLNotAllowed):
        validate_select("SELECT 1", dialect="oracle")


def test_row_cap_and_tables(db):
    d, _ = db
    assert d.tables() == ["orders"]
    assert len(d.query("SELECT * FROM orders")) == 10  # max_rows=10
    assert len(d.load_table("orders")) == 10


def test_unknown_table_and_bad_sql(db):
    d, _ = db
    with pytest.raises(SQLConnectionError):
        d.load_table("nope; DROP TABLE orders")
    with pytest.raises(SQLConnectionError):
        d.query("SELECT * FROM missing_table")


def test_connection_itself_is_read_only(db):
    """Even if the guard were bypassed, the connection cannot write."""
    from sqlalchemy import text

    d, p = db
    with pytest.raises(Exception):
        with d.engine.connect() as c:
            c.execute(text("DELETE FROM orders"))
            c.commit()
    assert sqlite3.connect(p).execute("SELECT count(*) FROM orders").fetchone()[0] == 100


def test_blocked_query_does_not_change_data(db):
    d, p = db
    with pytest.raises(SQLNotAllowed):
        d.query("SELECT 1; DELETE FROM orders")
    assert sqlite3.connect(p).execute("SELECT count(*) FROM orders").fetchone()[0] == 100


def test_missing_file_and_bad_urls():
    with pytest.raises(SQLConnectionError):
        ReadOnlyDB("sqlite:////nonexistent/dir/x.db")
    with pytest.raises(SQLConnectionError):
        ReadOnlyDB("oracle://u:p@h/db")
    with pytest.raises(SQLConnectionError):
        ReadOnlyDB("not a url")


def test_password_is_scrubbed_from_errors():
    msg = _scrub("could not connect user:Sup3rSecret@host failed with Sup3rSecret", "postgresql://user:Sup3rSecret@host/db")
    assert "Sup3rSecret" not in msg


def test_injection_style_table_name_is_quoted(db):
    d, _ = db
    with pytest.raises(SQLConnectionError):
        d.load_table('orders" ; DROP TABLE orders; --')
