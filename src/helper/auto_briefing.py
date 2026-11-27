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


def _template(df: pd.DataFrame, num: pd.DataFrame) -> str:
    miss = df.isna().to_numpy().mean() * 100
    out = [f"تحتوي البيانات على {len(df):,} صفاً و{df.shape[1]} عموداً، منها {num.shape[1]} رقمية، ونسبة القيم الناقصة {miss:.1f}%."]
    for c in list(num.columns)[:3]:
        s = num[c].dropna()
        first, last = s.iloc[0], s.iloc[-1]
        chg = f"{(last - first) / abs(first) * 100:+.1f}%" if first != 0 else "غير محسوب (القيمة الأولى صفر)"
        out.append(f"العمود «{c}»: المجموع {_f(s.sum())} والمتوسط {_f(s.mean())}، والتغير من أول صف إلى آخر صف {chg}.")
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
        text = _template(df, num)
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
