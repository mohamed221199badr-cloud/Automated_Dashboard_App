"""Auto-Briefing generator — يولد ملخص عربي تلقائي بعد رفع البيانات."""
import logging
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
        elif df[c].dtype == object and pd.to_numeric(s, errors="coerce").isna().all():
            k = pd.to_datetime(df[c].astype(str), errors="coerce")
        else:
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


def _template(df: pd.DataFrame, num: pd.DataFrame, chg: dict) -> str:
    miss = df.isna().to_numpy().mean() * 100
    out = [f"تحتوي البيانات على {len(df):,} صفاً و{df.shape[1]} عموداً، منها {num.shape[1]} رقمية، ونسبة القيم الناقصة {miss:.1f}%."]
    for c in list(num.columns)[:3]:
        s = num[c].dropna()
        extra = f"، والتغير من أول قيمة إلى آخر قيمة حسب التاريخ {chg[c]:+.1f}%" if chg.get(c) is not None else ""
        out.append(f"العمود «{c}»: المجموع {_f(s.sum())} والمتوسط {_f(s.mean())}{extra}.")
    if num.shape[1] == 1:
        s = num.iloc[:, 0].dropna()
        out.append(f"تتراوح قيم «{num.columns[0]}» بين {_f(s.min())} و{_f(s.max())}.")
    z = (num - num.mean()) / num.std(ddof=0).replace(0, np.nan)
    z = z.abs().stack()
    if len(z) and z.max() > 2.5:
        (row, col), val = z.idxmax(), num.loc[z.idxmax()]
        out.append(f"أبرز قيمة شاذة في «{col}» عند الصف رقم {row + 1} وقيمتها {_f(val)} (z = {z.max():.1f}).")
    else:
        out.append("لم أجد قيماً شاذة واضحة في الأعمدة الرقمية.")
    return " ".join(out)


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
                    return reply.strip()
            except Exception:
                logger.warning("LLM briefing failed, using the template", exc_info=True)
        return text
    except Exception:
        logger.exception("Auto-briefing failed")
        return MSG_ERROR
