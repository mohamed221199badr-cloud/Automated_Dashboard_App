"""Auto-Briefing generator — يولد ملخص عربي تلقائي بعد رفع البيانات."""
import logging
import re
from typing import Optional, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LLMClient = Callable[[str], str]

MSG_EMPTY = "لم أتمكن من العثور على بيانات كافية. الرجاء رفع ملف يحتوي على صفوف."
MSG_FEW = "البيانات قليلة جداً لاستخلاص ملخص. رفع ملف أكبر سيساعدني."
MSG_NO_NUM = "لم أجد أعمدة رقمية. تأكد أن الملف يحتوي على أرقام للتحليل."
MSG_ERROR = "تعذر إنشاء الملخص لهذه البيانات."


def _f(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def _changes(df: pd.DataFrame, num: pd.DataFrame) -> dict:
    res, key = {c: None for c in num.columns}, None
    for c in df.columns:
        s = df[c].dropna()
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            k = df[c]
        else:  # only real datetime columns: text is never parsed here, no fake "change" from row order
            continue
        if s.nunique() >= 3 and k.notna().sum() == len(s):
            key = k
            break
    if key is None:
        return res
    srt = num.iloc[np.argsort(key.to_numpy(), kind="stable")]
    for c in num.columns:
        v = srt[c].dropna()
        if len(v) >= 3 and v.iloc[0] != 0:
            res[c] = (v.iloc[-1] - v.iloc[0]) / abs(v.iloc[0]) * 100
    return res


def _top_kpis(num: pd.DataFrame, chg: dict, n: int = 3) -> list:
    """Top n numeric columns by |% change| (first to last by date). Skips 0/1 flags and counter-like ID columns."""
    rows = []
    for c, v in chg.items():
        if v is None or not np.isfinite(v):
            continue
        s = num[c].dropna()
        if s.nunique() <= 2 or (pd.api.types.is_integer_dtype(num[c]) and s.nunique() == len(s)):
            continue
        rows.append((c, float(v)))
    return sorted(rows, key=lambda t: abs(t[1]), reverse=True)[:n]


def _kpi_sentence(top: list) -> str:
    parts = [f"«{c}» {'ارتفع' if v > 0 else 'انخفض' if v < 0 else 'ثبت'} بنسبة {abs(v):.1f}%" for c, v in top]
    return "أكبر التغيرات من أول قيمة إلى آخر قيمة حسب التاريخ: " + "، ".join(parts) + "."


def _question(df: pd.DataFrame) -> str:
    """First of the suggested questions (template only, from column names), or ''."""
    try:
        from helper.suggested_questions import suggest_questions
        # prefer a column that is not a 0/1 flag (a "total of a flag" question is weak); fall back to all columns
        flags = [c for c in df.select_dtypes(include="number").columns if df[c].dropna().nunique() <= 2]
        view = df.drop(columns=flags)
        qs = suggest_questions(view if not view.select_dtypes(include="number").empty else df, llm_client=None, n=1)
        q = str(qs[0]).strip().replace(".", " ") if qs else ""
        return f"سؤال مقترح للاستكشاف: «{q}»." if q else ""
    except Exception:
        return ""


def _template(df: pd.DataFrame, num: pd.DataFrame, chg: dict) -> str:
    miss = df.isna().to_numpy().mean() * 100
    out = [f"تحتوي البيانات على {len(df):,} صفاً و{df.shape[1]} عموداً، منها {num.shape[1]} رقمية، ونسبة القيم الناقصة {miss:.1f}%."]
    top = _top_kpis(num, chg)
    if top:
        out.append(_kpi_sentence(top))
    for c in list(num.columns)[:1 if top else 2]:  # keep the whole briefing at 5 sentences at most
        s = num[c].dropna()
        out.append(f"العمود «{c}»: المجموع {_f(s.sum())} والمتوسط {_f(s.mean())}.")
    if num.shape[1] == 1 and not top:
        s = num.iloc[:, 0].dropna()
        out.append(f"تتراوح قيم «{num.columns[0]}» بين {_f(s.min())} و{_f(s.max())}.")
    z = (num - num.mean()) / num.std(ddof=0).replace(0, np.nan)
    z = z.abs().stack()
    if len(z) and z.max() > 2.5:
        (row, col), val = z.idxmax(), num.loc[z.idxmax()]
        out.append(f"أبرز قيمة شاذة في «{col}» عند الصف رقم {row + 1} وقيمتها {_f(val)} (z = {z.max():.1f}).")
    else:
        out.append("لم أجد قيماً شاذة واضحة في الأعمدة الرقمية.")
    q = _question(df)
    if q:
        out.append(q)
    return " ".join(out)


def _numbers_in(text: str) -> set:
    """Normalized numbers in text (no commas, no %, Arabic-Indic digits as ASCII). Never raises."""
    try:
        t = str(text).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,"))
        out = set()
        for m in re.findall(r"\d[\d,]*(?:\.\d+)?", t):
            m = m.replace(",", "").rstrip(".")
            out.add(m.rstrip("0").rstrip(".") if "." in m else m)
        return out
    except Exception:
        return set()


def _numbers_match(llm_text: str, allowed_text: str) -> bool:
    """True if every number in llm_text exists in allowed_text. No numbers in llm_text means True."""
    try:
        return _numbers_in(llm_text) <= _numbers_in(allowed_text)
    except Exception:
        return False


def generate_briefing(
    df: pd.DataFrame,
    llm_client: Optional[LLMClient] = None,
) -> str:
    """يولد ملخص عربي (4-5 جمل) يشرح أهم ما في البيانات."""
    try:
        if not isinstance(df, pd.DataFrame) or df.empty:
            return MSG_EMPTY
        if len(df) < 2:
            return MSG_FEW
        df = df.reset_index(drop=True)
        num = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        num = num.loc[:, num.notna().any()]
        if num.shape[1] == 0:
            return MSG_NO_NUM
        text = _template(df, num, _changes(df, num))
        if llm_client is not None:
            try:
                reply = llm_client("أعد صياغة هذا الملخص بالعربية في 4-5 جمل وبحد أقصى 150 كلمة دون تغيير أي رقم:\n" + text)
                if isinstance(reply, str) and reply.strip():
                    if not _numbers_match(reply, text):
                        return text
                    return reply.strip()
            except Exception:
                logger.warning("LLM briefing failed, using the template", exc_info=True)
        return text
    except Exception:
        logger.exception("Auto-briefing failed")
        return MSG_ERROR
