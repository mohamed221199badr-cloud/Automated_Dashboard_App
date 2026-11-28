"""Suggested questions: ideas for what to ask about the data, built from column names only (never values)."""
import logging
from typing import Callable, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)
MAX_Q = 5


def _schema(df: pd.DataFrame):
    nums, cats, dates = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            dates.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            nums.append(c)
        elif (s.dtype == object or str(s.dtype) == "category") and s.nunique() < 50:
            cats.append(c)
    return nums, cats, dates


def _is_measure(s: pd.Series) -> bool:
    """A real measure: more than 2 distinct values and not a row counter / ID. 0/1 flags are not business totals."""
    v = s.dropna()
    return v.nunique() > 2 and not (pd.api.types.is_integer_dtype(s) and v.nunique() == len(v))


def _template(df: pd.DataFrame, n: int) -> List[str]:
    nums, cats, dates = _schema(df)
    nums = [c for c in nums if _is_measure(df[c])] + [c for c in nums if not _is_measure(df[c])]  # measures first, stable
    qs = []
    for c in nums:
        qs.append(f"ما هو إجمالي {c}؟")
        if cats:
            qs.append(f"ما هو متوسط {c} حسب {cats[0]}؟")
        if dates:
            qs.append(f"كيف تغير {c} عبر {dates[0]}؟")
    qs += [f"ما هو متوسط {nums[0]} حسب {k}؟" for k in cats[1:]] if nums else []
    return list(dict.fromkeys(qs))[:n]


def suggest_questions(df: pd.DataFrame, llm_client: Optional[Callable[[str], str]] = None, n: int = 5) -> List[str]:
    """Return up to n Arabic questions. Never raises; returns [] when nothing fits."""
    try:
        n = min(max(int(n), 0), MAX_Q)
        if not isinstance(df, pd.DataFrame) or df.empty or n == 0:
            return []
        if llm_client is not None:
            try:
                cols = "، ".join(map(str, df.columns))
                reply = llm_client(f"بناءً على أعمدة البيانات دي فقط (بدون قيم): {cols}، اقترح 5 أسئلة تحليلية بالعربي. سؤال في كل سطر. بدون ترقيم. بدون شرح.")
                lines = [ln.strip(" \t-*•") for ln in str(reply).splitlines()]
                qs = [ln for ln in lines if ln and ln[-1] in "؟?"]
                if qs:
                    return qs[:n]
            except Exception:
                logger.warning("LLM suggestions failed, using the template", exc_info=True)
        return _template(df, n)
    except Exception:
        logger.exception("suggest_questions failed")
        return []
