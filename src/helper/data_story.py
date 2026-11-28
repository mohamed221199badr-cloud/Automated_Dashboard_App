"""Data story: arranges facts that fixed pandas code already computed as opening, 3 points and closing (Arabic).

Numbers are never computed by an AI. An optional LLM may only reword; its reply is used only if it keeps exactly the
same numbers, otherwise the fixed template is returned.
"""
import logging
import re
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from helper.auto_briefing import _changes, _f, _top_kpis
from helper.suggested_questions import suggest_questions

logger = logging.getLogger(__name__)

LLMClient = Callable[[str], str]
TITLE = "قصة البيانات في دقيقة"
EMPTY = {"title": TITLE, "opening": "", "points": [], "closing": "", "text": "", "reworded": False}

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _numbers(text: str) -> List[str]:
    """Normalized numbers in a text (Arabic-Indic digits allowed, thousands commas and trailing dots dropped)."""
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", str(text).translate(_AR_DIGITS))
    return sorted(n.replace(",", "") for n in found)


def _anomaly(num: pd.DataFrame) -> Optional[str]:
    z = (num - num.mean()) / num.std(ddof=0).replace(0, np.nan)
    z = z.abs().stack()
    if len(z) and z.max() > 2.5:
        row, col = z.idxmax()
        return f"فيه قيمة تستاهل نبص عليها: «{col}» في الصف رقم {row + 1} وقيمتها {_f(num.at[row, col])} وبعيدة عن باقي القيم."
    return None


def _why_point(why: Optional[Dict]) -> Optional[str]:
    try:
        items = (why or {}).get("items") or []
        if not items:
            return None
        top = items[0]
        how = ("بين أول فترة وآخر فترة مرتبين بالتاريخ" if why.get("mode") == "temporal"
               else "في مقارنة نص الصفوف التاني بالأول (مفيش عمود تاريخ، فدي مش تغيّر زمني)")
        return f"لو سألنا ليه «{why['m']}» اتغيّر؟ أكبر تأثير جه من «{top['category']}» بتغيير {top['delta']:+,.2f} {how}."
    except Exception:
        return None


def _business_col(num: pd.DataFrame):
    """First numeric column that is a real measure: not a 0/1 flag and not a row counter / ID."""
    cols = _measure_cols(num)
    return cols[0] if cols else None


def _measure_cols(num: pd.DataFrame) -> list:
    out = []
    for c in num.columns:
        s = num[c].dropna()
        if s.nunique() <= 2 or (pd.api.types.is_integer_dtype(num[c]) and s.nunique() == len(s)):
            continue
        out.append(c)
    return out


def _template(df: pd.DataFrame, num: pd.DataFrame, why: Optional[Dict]) -> Dict:
    miss = df.isna().to_numpy().mean() * 100
    chg = _changes(df, num)
    top = _top_kpis(num, chg)
    pts = [f"البيانات فيها {len(df):,} صف و{df.shape[1]} عمود، منهم {num.shape[1]} رقمي، ونسبة القيم الناقصة {miss:.1f}%."]
    extra = []
    if top:
        parts = [f"«{c}» {'زاد' if v > 0 else 'قلّ' if v < 0 else 'ثبت'} بنسبة {abs(v):.1f}%" for c, v in top]
        extra.append("أكبر التغيرات من أول قيمة لآخر قيمة حسب التاريخ: " + "، ".join(parts) + ".")
    w = _why_point(why)
    if w:
        extra.append(w)
    a = _anomaly(num[_measure_cols(num)]) if _measure_cols(num) else None
    if a:
        extra.append(a)
    c0 = _business_col(num)
    s = num[c0].dropna() if c0 is not None else pd.Series(dtype=float)
    if c0 is not None and len(s):
        extra.append(f"«{c0}» مجموعه {_f(s.sum())} ومتوسطه {_f(s.mean())}.")
    pts += extra[:2]
    pts = pts[:3]
    opening = "تعالى نحكي قصة البيانات دي في دقيقة، من غير تعقيد."
    q = suggest_questions(df, llm_client=None, n=1)
    q = str(q[0]).replace(".", " ") if q else ""
    closing = (f"والسؤال اللي يستاهل نكمل بيه: «{q}»." if q else "ده أهم اللي ظهر، ونقدر نكمل بأسئلة أعمق.")
    return {"title": TITLE, "opening": opening, "points": pts, "closing": closing}


def _compose(parts: Dict) -> str:
    body = [parts["opening"]] + [f"{i}) {p}" for i, p in enumerate(parts["points"], 1)] + [parts["closing"]]
    return "🎬 " + parts["title"] + "\n\n" + "\n\n".join(body)


def _reword(parts: Dict, llm_client: LLMClient) -> Optional[Dict]:
    """One LLM call, one line per section. Accepted only when the line count and every number are unchanged."""
    lines = [parts["opening"]] + list(parts["points"]) + [parts["closing"]]
    reply = llm_client("أعد صياغة كل سطر بالعربي البسيط بأسلوب قصة قصيرة، من غير تغيير أي رقم أو اسم عمود أو إضافة معلومة جديدة. "
                       "ارجع نفس عدد الأسطر، سطر لكل سطر، بدون ترقيم:\n" + "\n".join(lines))
    new = [ln.strip() for ln in str(reply).splitlines() if ln.strip()]
    if len(new) != len(lines):
        return None
    if any(_numbers(a) != _numbers(b) for a, b in zip(lines, new)):
        return None
    out = dict(parts)
    out["opening"], out["points"], out["closing"] = new[0], new[1:-1], new[-1]
    return out


def build_story(df: pd.DataFrame, why: Optional[Dict] = None, llm_client: Optional[LLMClient] = None) -> Dict:
    """Return {"title","opening","points","closing","text","reworded"}. Never raises; empty text when nothing to say.

    `why` is an optional explain_change result plus its choice: {"m", "d", "mode", "items"}.
    """
    try:
        if not isinstance(df, pd.DataFrame) or df.empty or len(df) < 2:
            return dict(EMPTY)
        df = df.reset_index(drop=True)
        num = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        num = num.loc[:, num.notna().any()]
        if num.shape[1] == 0:
            return dict(EMPTY)
        parts = _template(df, num, why)
        reworded = False
        if llm_client is not None:
            try:
                new = _reword(parts, llm_client)
                if new:
                    parts, reworded = new, True
            except Exception:
                logger.warning("LLM story failed, using the template", exc_info=True)
        parts["text"] = _compose(parts)
        parts["reworded"] = reworded
        return parts
    except Exception:
        logger.exception("data story failed")
        return dict(EMPTY)
