"""Turn an uploaded file (or the bundled sample) into a pandas DataFrame."""
import json
import os
import sqlite3
import tempfile

import pandas as pd

from app.security.upload_limits import UploadError, check_upload

DEFAULT_DATASET = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "models", "WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _bytes(upload) -> bytes:
    if hasattr(upload, "getvalue"):
        return upload.getvalue()
    pos = upload.tell() if hasattr(upload, "tell") else 0
    data = upload.read()
    if hasattr(upload, "seek"):
        upload.seek(pos)
    return data


def _read_csv(raw: bytes, **kw) -> pd.DataFrame:
    import io

    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    raise UploadError("Could not decode the file text.")


def _read_sqlite(raw: bytes) -> pd.DataFrame:
    """First table of a SQLite file, opened read-only."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp.write(raw)
        path = tmp.name
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            if not tables:
                raise UploadError("The database has no tables.")
            return pd.read_sql('SELECT * FROM "%s"' % tables[0].replace('"', '""'), conn)
        except sqlite3.DatabaseError as e:
            raise UploadError(f"Not a valid SQLite database: {e}")
        finally:
            conn.close()
    finally:
        os.remove(path)


def load_upload(upload, max_mb: float = 200) -> pd.DataFrame:
    """Validate and parse a Streamlit-like upload (needs .name and .read()/.getvalue())."""
    raw = _bytes(upload)
    ext = check_upload(upload.name, len(raw), max_mb=max_mb)
    import io

    try:
        if ext == "csv":
            df = _read_csv(raw)
        elif ext in ("xlsx", "xls"):
            df = pd.read_excel(io.BytesIO(raw))
        elif ext == "json":
            try:
                df = pd.read_json(io.BytesIO(raw))
            except ValueError:
                df = pd.json_normalize(json.loads(raw.decode("utf-8-sig")))
        elif ext == "txt":
            df = _read_csv(raw, sep=None, engine="python")
        else:
            df = _read_sqlite(raw)
    except UploadError:
        raise
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, json.JSONDecodeError) as e:
        raise UploadError(f"Could not read the file as .{ext}: {e}")
    if df.empty or df.shape[1] == 0:
        raise UploadError("The file has no data rows.")
    return df
