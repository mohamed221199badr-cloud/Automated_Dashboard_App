"""Static checks for user-supplied SQL. Only a single read-only SELECT is ever allowed.

This is one layer. The connection itself is also opened read-only (see app/data/sql.py), so even
a bypass of this parser cannot write.
"""
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# Functions that read files, load code, call the OS or sleep (denial of service).
BLOCKED_FUNCTIONS = {
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer",
    "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_sleep", "lo_import", "lo_export", "dblink",
    "copy", "load_file", "sleep", "benchmark", "xp_cmdshell", "set_config",
}
ALLOWED_DIALECTS = ("sqlite", "postgres", "mysql")


class SQLNotAllowed(ValueError):
    """The query was rejected. The message is safe to show to the user."""


def validate_select(sql: str, dialect: str = "sqlite") -> str:
    """Return the cleaned single SELECT statement or raise SQLNotAllowed."""
    if dialect not in ALLOWED_DIALECTS:
        raise SQLNotAllowed(f"Unsupported database type '{dialect}'.")
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        raise SQLNotAllowed("The query is empty.")
    try:
        statements = sqlglot.parse(text, read=dialect)
    except ParseError as e:
        raise SQLNotAllowed(f"Could not parse the query: {str(e).splitlines()[0]}")
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SQLNotAllowed("Only one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Subquery)) and not (
            isinstance(tree, exp.With)):
        raise SQLNotAllowed("Only SELECT queries are allowed.")
    for node in tree.walk():
        n = node[0] if isinstance(node, tuple) else node
        if isinstance(n, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
                          exp.Merge, exp.Pragma, exp.Attach, exp.Detach, exp.Set, exp.Transaction,
                          exp.Commit, exp.Rollback, exp.Into, exp.Copy)):
            raise SQLNotAllowed("Only SELECT queries are allowed (found a statement that changes data or settings).")
        if isinstance(n, exp.Func):
            name = (n.sql_name() if hasattr(n, "sql_name") else type(n).__name__).lower()
            if isinstance(n, exp.Anonymous):
                name = str(n.name).lower()
            if name in BLOCKED_FUNCTIONS:
                raise SQLNotAllowed(f"The function '{name}' is not allowed.")
        if isinstance(n, exp.Lock):
            raise SQLNotAllowed("Locking clauses are not allowed.")
    return text
