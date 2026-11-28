"""Which categories drive the change in a metric? Splits the rows in half (by row order) and compares the sums."""
import logging
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def explain_change(df: pd.DataFrame, metric: str, dimension: str, n: int = 3) -> List[Dict]:
    """Top n categories of `dimension` by |change| of the `metric` sum, second half vs first half. [] on any error."""
    try:
        if not isinstance(df, pd.DataFrame) or df.empty or metric not in df.columns or dimension not in df.columns:
            return []
        if not pd.api.types.is_numeric_dtype(df[metric]) or pd.api.types.is_bool_dtype(df[metric]):
            return []
        d = df[[metric, dimension]].dropna(subset=[dimension]).reset_index(drop=True)  # a copy: the input is never touched
        mid = len(d) // 2
        if mid == 0 or int(n) <= 0:
            return []
        first, second = d.iloc[:mid], d.iloc[mid:]
        a = first.groupby(dimension)[metric].sum()
        b = second.groupby(dimension)[metric].sum()
        delta = b.sub(a, fill_value=0).dropna()
        total = float(first[metric].sum())
        top = delta.reindex(delta.abs().sort_values(ascending=False, kind="stable").index).head(int(n))
        return [{"category": str(k), "delta": float(v), "pct": float(v / abs(total) * 100) if total != 0 else 0.0}
                for k, v in top.items()]
    except Exception:
        logger.exception("explain_change failed")
        return []
