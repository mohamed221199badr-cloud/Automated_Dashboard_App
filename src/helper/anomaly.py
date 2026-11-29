import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def detect_anomalies(df: pd.DataFrame, max_items: int = 5) -> List[dict]:
    """Z-score anomalies in numeric columns (>= 10 non-null values). No LLM, no mutation, never raises.
    |z| > 3.0 is "high", 2.5 < |z| <= 3.0 is "medium". Sorted by |z| descending, cut to max_items.
    row_index is the row position (0-based); z uses the sample standard deviation."""
    try:
        if not isinstance(df, pd.DataFrame) or df.empty:
            return []
        num = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        found = []
        for col in num.columns:
            s = num[col].reset_index(drop=True)
            if s.notna().sum() < 10:
                continue
            std = s.std()
            if not std or np.isnan(std):
                continue
            z = (s - s.mean()) / std
            for i in z.index[z.abs() > 2.5]:
                found.append({"column": str(col), "row_index": int(i), "value": float(s[i]), "zscore": float(z[i]),
                              "severity": "high" if abs(z[i]) > 3.0 else "medium"})
        found.sort(key=lambda d: abs(d["zscore"]), reverse=True)
        return found[:max(0, int(max_items))]
    except Exception:
        logger.warning("anomaly detection failed", exc_info=True)
        return []
