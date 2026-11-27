"""Read-only SQL access through SQLAlchemy. Credentials stay in memory and are scrubbed from errors."""
import re
import sqlite3
from typing import List, Optional

import pandas as pd
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine, make_url

from app.security.sql_guard import ALLOWED_DIALECTS, SQLNotAllowed, validate_select

DIALECT_BY_DRIVER = {"sqlite": "sqlite", "postgresql": "postgres", "mysql": "mysql"}


class SQLConnectionError(ValueError):
    """Connecting or querying failed. The message never contains the password."""


def _scrub(msg: str, url: str) -> str:
    try:
        pw = make_url(url).password
    except Exception:
        pw = None
    if pw:
        msg = msg.replace(pw, "***")
    return re.sub(r"(://[^:/\s]+:)[^@\s]+@", r"\1***@", msg)


def _dialect_of(url: str) -> str:
    try:
        backend = make_url(url).get_backend_name()
    except Exception as e:
        raise SQLConnectionError("That does not look like a valid database URL.") from e
    if backend not in DIALECT_BY_DRIVER:
        raise SQLConnectionError(f"Unsupported database '{backend}'. Supported: {', '.join(DIALECT_BY_DRIVER)}.")
    return DIALECT_BY_DRIVER[backend]


def make_readonly_engine(url: str, timeout_s: int = 30) -> Engine:
    """Build an engine whose every connection is read-only and time-limited."""
    dialect = _dialect_of(url)
    u = make_url(url)
    if dialect == "sqlite":
        if not u.database or u.database == ":memory:":
            raise SQLConnectionError("Give the path of an existing SQLite file.")
        path = u.database
        engine = create_engine(f"sqlite:///file:{path}?mode=ro&uri=true")

        @event.listens_for(engine, "connect")
        def _sqlite_ro(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA query_only = ON")
            started = {"t": None}
            import time

            def _guard():
                if started["t"] is None:
                    started["t"] = time.monotonic()
                return 1 if time.monotonic() - started["t"] > timeout_s else 0

            dbapi_conn.set_progress_handler(_guard, 100000)
        return engine

    engine = create_engine(url, pool_pre_ping=True)

    @event.listens_for(engine, "connect")
    def _server_ro(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        if dialect == "postgres":
            cur.execute("SET default_transaction_read_only = on")
            cur.execute(f"SET statement_timeout = {int(timeout_s) * 1000}")
        else:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {int(timeout_s) * 1000}")
        cur.close()
    return engine


class ReadOnlyDB:
    def __init__(self, url: str, max_rows: int = 100_000, timeout_s: int = 30):
        self._url = url
        self.dialect = _dialect_of(url)
        self.max_rows = int(max_rows)
        try:
            self.engine = make_readonly_engine(url, timeout_s)
            with self.engine.connect() as c:
                c.execute(text("SELECT 1"))
        except SQLConnectionError:
            raise
        except Exception as e:
            raise SQLConnectionError("Could not connect: " + _scrub(str(e).splitlines()[0], url))

    def tables(self) -> List[str]:
        try:
            return sorted(inspect(self.engine).get_table_names())
        except Exception as e:
            raise SQLConnectionError(_scrub(str(e).splitlines()[0], self._url))

    def query(self, sql: str) -> pd.DataFrame:
        """Run one validated SELECT with a hard row cap."""
        clean = validate_select(sql, self.dialect)
        wrapped = f"SELECT * FROM ({clean}) AS _q LIMIT {self.max_rows}"
        try:
            with self.engine.connect() as c:
                return pd.read_sql(text(wrapped), c)
        except SQLNotAllowed:
            raise
        except Exception as e:
            raise SQLConnectionError("Query failed: " + _scrub(str(e).splitlines()[0], self._url))

    def load_table(self, table: str) -> pd.DataFrame:
        if table not in self.tables():
            raise SQLConnectionError(f"Unknown table '{table}'.")
        quoted = self.engine.dialect.identifier_preparer.quote(table)
        return self.query(f"SELECT * FROM {quoted}")

    def close(self):
        self.engine.dispose()
