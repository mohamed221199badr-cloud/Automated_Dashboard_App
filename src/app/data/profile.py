"""Deterministic schema profile of a DataFrame. No LLM, JSON-serialisable output."""
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v if isinstance(v, (int, float, str, bool)) else str(v)


def _numeric_text_share(s: pd.Series) -> float:
    """Share of non-empty text values that parse as numbers (catches numbers stored as text)."""
    txt = s.dropna().astype(str).str.strip()
    txt = txt[txt != ""]
    if txt.empty:
        return 0.0
    return float(pd.to_numeric(txt, errors="coerce").notna().mean())


def column_kind(s: pd.Series) -> str:
    n = len(s)
    nunique = s.nunique(dropna=True)
    if s.notna().sum() == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        if n > 0 and nunique == n and pd.api.types.is_integer_dtype(s) and n > 20:
            return "id"
        return "numeric"
    if nunique <= 2 and nunique > 0:
        return "categorical"
    if _numeric_text_share(s) > 0.9:
        return "numeric_as_text"
    if n > 0 and nunique / n > 0.95 and n > 20:
        return "id"
    if nunique <= max(50, 0.05 * n):
        return "categorical"
    return "text"


def profile_column(s: pd.Series) -> Dict[str, Any]:
    n = len(s)
    nulls = int(s.isna().sum())
    blanks = int((s.astype(str).str.strip() == "").sum()) if s.dtype == object else 0
    kind = column_kind(s)
    info: Dict[str, Any] = {
        "name": str(s.name), "dtype": str(s.dtype), "kind": kind,
        "nulls": nulls, "null_pct": round(100 * nulls / n, 2) if n else 0.0,
        "blank_strings": blanks, "unique": int(s.nunique(dropna=True)),
        "sample": [_py(v) for v in s.dropna().head(3).tolist()],
    }
    if kind == "numeric":
        d = s.describe()
        info["stats"] = {k: _py(d[k]) for k in ("min", "mean", "std", "max") if k in d}
    elif kind == "numeric_as_text":
        num = pd.to_numeric(s.astype(str).str.strip(), errors="coerce")
        info["unparsable"] = int(num.isna().sum() - nulls)
    elif kind == "categorical":
        vc = s.value_counts().head(5)
        info["top_values"] = {str(k): int(v) for k, v in vc.items()}
    return info


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    cols: List[Dict[str, Any]] = [profile_column(df[c]) for c in df.columns]
    warnings: List[str] = []
    dup = int(df.duplicated().sum())
    if dup:
        warnings.append(f"{dup} duplicate rows.")
    for c in cols:
        if c["unique"] <= 1 and len(df) > 1 and c["kind"] != "empty":
            warnings.append(f"Column '{c['name']}' has a single value.")
        if c["null_pct"] >= 25:
            warnings.append(f"Column '{c['name']}' is {c['null_pct']}% empty.")
        if c["kind"] == "numeric_as_text":
            extra = f" ({c['unparsable']} values are not numbers)" if c.get("unparsable") else ""
            warnings.append(f"Column '{c['name']}' looks numeric but is stored as text{extra}.")
        if c["blank_strings"]:
            warnings.append(f"Column '{c['name']}' has {c['blank_strings']} blank text values.")
    return {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024 / 1024, 2),
        "duplicate_rows": dup, "column_profiles": cols, "warnings": warnings,
    }
