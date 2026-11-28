"""Which categories drive the change in a metric? Compares the sums of the second half with the first half: sorted by a datetime column when there is one (temporal), else by row order (halves)."""
import logging
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def _date_col(df: pd.DataFrame):
    """First real datetime column with at least 2 valid values (object columns are never parsed), else None."""
    for c in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        if df[c].notna().sum() >= 2:
            return c
    return None


def explain_change(df: pd.DataFrame, metric: str, dimension: str, n: int = 3, mode: str = "auto") -> Dict:
    """Top n categories of `dimension` by |change| of the `metric` sum, second half vs first half.

    mode: "auto" (temporal if a datetime column exists, else halves), "temporal" or "halves".
    Returns {"mode": "temporal"|"halves", "items": [{"category","delta","pct"}]}. Never raises: items is [] on error.
    """
    used = "halves"
    try:
        if not isinstance(df, pd.DataFrame) or df.empty or metric not in df.columns or dimension not in df.columns:
            return {"mode": used, "items": []}
        if not pd.api.types.is_numeric_dtype(df[metric]) or pd.api.types.is_bool_dtype(df[metric]):
            return {"mode": used, "items": []}
        dc = _date_col(df) if mode in ("auto", "temporal") else None
        if dc is not None and dc not in (metric, dimension):
            d = df[[metric, dimension, dc]].dropna(subset=[dimension, dc]).sort_values(dc, kind="stable")
            d = d[[metric, dimension]].reset_index(drop=True)  # sorted copy: the input is never touched
            used = "temporal"
        else:
            d = df[[metric, dimension]].dropna(subset=[dimension]).reset_index(drop=True)
        mid = len(d) // 2
        if mid == 0 or int(n) <= 0:
            return {"mode": used, "items": []}
        first, second = d.iloc[:mid], d.iloc[mid:]
        a = first.groupby(dimension)[metric].sum()
        b = second.groupby(dimension)[metric].sum()
        delta = b.sub(a, fill_value=0).dropna()
        total = float(first[metric].sum())
        top = delta.reindex(delta.abs().sort_values(ascending=False, kind="stable").index).head(int(n))
        items = [{"category": str(k), "delta": float(v), "pct": float(v / abs(total) * 100) if total != 0 else 0.0}
                 for k, v in top.items()]
        return {"mode": used, "items": items}
    except Exception:
        logger.exception("explain_change failed")
        return {"mode": "halves", "items": []}
