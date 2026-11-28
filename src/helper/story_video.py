"""Story video: slides with captions (Pillow) + Arabic narration stitched into an mp4 with ffmpeg.

The app passes tts=default_tts: the slide text is sent to an external voice service (edge-tts, then gTTS as fallback).
This is a demo decision by the owner. With tts=None the module makes a silent video and makes no external call.

All text and numbers come from helper.data_story.build_story and the fixed pandas helpers; this module only draws them
and reads them aloud. It never raises: make_story_video returns {"ok": False, "error": ...} when something is missing
(no internet for the voice, no ffmpeg, no font) and the app keeps showing the text story.
"""
import asyncio
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

W, H, S = 1280, 720, 2  # video size, drawing is done at S times and scaled down
FONT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts", "Cairo.ttf")
VOICES = ("ar-EG-ShakirNeural", "ar-EG-SalmaNeural")
RATE = "-10%"
PITCH = "+0Hz"  # the owner preferred the earlier voice settings
BG1, BG2, CARD = (11, 18, 38), (23, 37, 84), (30, 41, 80)
FG, ACC, ACC2, MUT, UP, DOWN = (241, 245, 249), (56, 189, 248), (167, 139, 250), (148, 163, 184), (52, 211, 153), (248, 113, 113)

TTS = Callable[[str, str], None]  # (text, out_mp3_path); raises on failure


class VideoError(Exception):
    pass


# ---------- speech text: numbers as Arabic words ----------
_ONES = ["صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة", "عشرة", "حداشر", "اتناشر",
         "تلاتاشر", "أربعتاشر", "خمستاشر", "ستاشر", "سبعتاشر", "تمنتاشر", "تسعتاشر"]
_TENS = {20: "عشرين", 30: "تلاتين", 40: "أربعين", 50: "خمسين", 60: "ستين", 70: "سبعين", 80: "تمانين", 90: "تسعين"}
_HUND = {100: "مية", 200: "ميتين", 300: "تلتمية", 400: "ربعمية", 500: "خمسمية", 600: "ستمية", 700: "سبعمية",
         800: "تمنمية", 900: "تسعمية"}
_NUM_RE = r"[+-]?\d[\d,]*(?:\.\d+)?%?"


def _words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        o, t = n % 10, n - n % 10
        return _TENS[t] if o == 0 else f"{_ONES[o]} و{_TENS[t]}"
    if n < 1000:
        h, r = n - n % 100, n % 100
        return _HUND[h] if r == 0 else f"{_HUND[h]} و{_words(r)}"
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        kw = "ألف" if k == 1 else "ألفين" if k == 2 else f"{_words(k)} آلاف" if k <= 10 else f"{_words(k)} ألف"
        return kw if r == 0 else f"{kw} و{_words(r)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        mw = "مليون" if m == 1 else "مليونين" if m == 2 else f"{_words(m)} مليون"
        return mw if r == 0 else f"{mw} و{_words(r)}"
    return " ".join(_ONES[int(c)] for c in str(n))  # huge numbers: digit by digit


def speak_number(tok: str) -> str:
    sign = "زائد " if tok.startswith("+") else "ناقص " if tok.startswith("-") else ""
    t = tok.lstrip("+-").replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    ip, _, fp = t.partition(".")
    s = _words(int(ip)) if ip else "صفر"
    if fp and set(fp) != {"0"}:
        s += " فاصلة " + " ".join(_ONES[int(c)] for c in fp.rstrip("0"))
    return sign + s + (" في المية" if pct else "")


def speech_text(t: str) -> str:
    t = str(t).replace("«", "").replace("»", "")
    t = re.sub(_NUM_RE, lambda m: " " + speak_number(m.group(0).rstrip(",")) + " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------- spoken script: short colloquial sentences, business meaning, rounded numbers ----------
_ORD = ["الأول", "التاني", "التالت"]


def _num(x) -> float:
    return float(str(x).replace(",", "").rstrip("."))


def say(x, pct: bool = False) -> str:
    """Number as spoken Egyptian Arabic. Rounds like a person would and says 'حوالي' whenever the spoken value differs
    from the figure shown on screen, so speech is never more precise or different than the screen."""
    v = _num(x)
    a = abs(v)
    if a >= 1000:
        mag = 10 ** (len(str(int(a))) - 2)
        r_ = int(round(a / mag) * mag)
    elif a < 10 and a != int(a):
        r_ = round(a, 1)
    else:
        r_ = round(a)
    tok = f"{r_:.1f}" if isinstance(r_, float) and r_ != int(r_) else f"{int(r_)}"
    out = ("حوالي " if abs(r_ - a) > 1e-9 else "") + speak_number(tok)
    return out + (" في المية" if pct else "")


class _Names:
    """Latin column names sound odd in an Arabic voice, so the voice says 'the first indicator' while the screen shows the name."""
    def __init__(self, columns=None):
        self.seen = []
        self.order = [str(c) for c in (list(columns) if columns is not None else [])]  # ordinals follow column order, so a name is the same on every slide

    def col(self, name: str) -> str:
        if re.search(r"[\u0600-\u06FF]", name):
            return name
        if name in self.order:
            i = [c for c in self.order if not re.search(r"[\u0600-\u06FF]", c)].index(name)
        else:
            if name not in self.seen:
                self.seen.append(name)
            i = self.seen.index(name)
        return "المؤشر " + (_ORD[i] if i < 3 else "ده")

    @staticmethod
    def cat(name: str) -> str:
        return name if re.search(r"[\u0600-\u06FF]", name) else "الفئة دي"


def _script(i: int, p: str, nm: "_Names", d: pd.DataFrame) -> Dict:
    """(meaning, next, speech) for one story point; every number is parsed back out of the code-built text."""
    m = re.search(r"فيها ([\d,]+) صف و([\d,]+) عمود، منهم ([\d,]+) رقمي، ونسبة القيم الناقصة ([\d.]+)%", p)
    if m:
        rows, cols, k, miss = m.groups()
        none_missing = not bool(d.isna().to_numpy().any())  # exact, not the rounded % shown in the text
        tiny = (not none_missing) and _num(miss) == 0
        meaning = ("مفيش قيم ناقصة، يعني الأرقام مبنية على داتا كاملة." if none_missing
                   else "فيه قيم ناقصة قليلة جدا، فالأرقام تقريبا كاملة." if tiny
                   else "فيه قيم ناقصة، فالأرقام ممكن تتأثر بيها.")
        nxt = "اتأكد إن الأعمدة دي هي اللي بتقيس شغلك فعلا."
        def cnt(n, a, b, c=None):
            q = int(_num(n))
            return a if q == 1 else (c or f"{say(n)} {a}") if q == 2 and c else f"{say(n)} {b if 3 <= q <= 10 else a}"
        kk = int(_num(k))
        ksp = ("ومفيش فيها أعمدة أرقام تتحسب. " if kk == 0 else "منهم عمود واحد بس أرقام. " if kk == 1
               else f"منهم {say(k)} أعمدة أرقام تقدر تحسب عليها. ")
        sp = (f"عندك {cnt(rows, 'صف', 'صفوف')} و{cnt(cols, 'عمود', 'أعمدة', 'عمودين')}. " + ksp
              + ("ومفيش قيم ناقصة. " if none_missing
                 else "وفيه قيم ناقصة قليلة جدا. " if tiny else f"وفيه {say(miss, True)} قيم ناقصة، فخد الأرقام بحذر. "))
        return {"meaning": meaning, "next": nxt, "speech": sp}
    if "أكبر التغيرات" in p:
        items = re.findall(r"«(.+?)» (زاد|قلّ|ثبت) بنسبة ([\d.]+)%", p)
        if items:
            parts = []
            for c, d, v in items[:3]:
                parts.append(f"{nm.col(c)} {'زاد' if d == 'زاد' else 'قل' if d == 'قلّ' else 'ثبت'}" + ("" if d == "ثبت" else f" {say(v, True)}"))
            meaning = "ده اتجاه من أول قيمة لآخر قيمة، مش تفسير للسبب."
            nxt = "ابدأ بأكبر مؤشر اتغيّر واسأل إيه اللي اتغير في الفترة دي."
            return {"meaning": meaning, "next": nxt,
                    "speech": "من أول الفترة لآخرها. " + ". و".join(parts) + ". ده اتجاه مش تفسير. " + nxt}
    if "لو سألنا ليه" in p:
        w = re.search(r"«(.+?)» اتغيّر؟ أكبر تأثير جه من «(.+?)» بتغيير ([+-][\d,.]+)", p)
        if w:
            mm, cat, dl = w.groups()
            halves = "مش تغيّر زمني" in p
            meaning = ("ده تقسيم للصفوف نصين مش زمن، فاعتبره إشارة مش حكم." if halves
                       else "الفئة دي أكتر واحدة بتحرك الرقم، فهي أول مكان تدور فيه.")
            nxt = "قارنها بالباقي وشوف إيه اللي مختلف فيها."
            dirw = "زيادة" if _num(dl) > 0 else "نقص"
            body = (f"أكبر فرق في «{mm}» جه من «{cat}»: {'زيادة' if _num(dl) > 0 else 'نقص'} {abs(_num(dl)):,.2f} لما قارنا النص التاني من الداتا بالنص الأول. "
                    "مفيش تواريخ، فده مجرد مؤشر." if halves else
                    f"«{mm}» اتغيّر بين أول الفترة وآخرها، وأكبر مساهم في التغيير كان «{cat}»: {'زيادة' if _num(dl) > 0 else 'نقص'} {abs(_num(dl)):,.2f}.")
            return {"body": body, "meaning": meaning, "next": nxt,
                    "speech": f"لو عايز تعرف ليه {nm.col(mm)} اتغيّر. أكبر تأثير كان من {nm.cat(cat)}، {dirw} {say(dl.lstrip('+-'))}. "
                              + meaning + " " + nxt}
    if "فيه قيمة تستاهل" in p:
        a = re.search(r"«(.+?)» في الصف رقم ([\d,]+) وقيمتها ([+-]?[\d,.]+)", p)
        if a:
            meaning = "قيمة بعيدة عن الباقي: ممكن تكون فرصة أو غلطة إدخال."
            nxt = "راجع الصف ده بنفسك قبل ما تبني عليه قرار."
            return {"meaning": meaning, "next": nxt,
                    "speech": f"فيه قيمة غريبة في {nm.col(a.group(1))}، في الصف رقم {say(a.group(2))}، وقيمتها {say(a.group(3))}. " + meaning + " " + nxt}
    t = re.search(r"إجمالي «(.+?)» في الداتا كلها: ([+-]?[\d,.]+?)\.?$", p)
    if t:
        meaning = "ده الرقم الكلي اللي بتحاسب عليه، يعني الحجم الحقيقي للشغل."
        nxt = "القرار: قارن الرقم ده بالفترة اللي فاتت أو بهدفك، عشان تعرف ماشي كويس ولا محتاج تتحرك."
        return {"body": f"إجمالي «{t.group(1)}» في الداتا كلها: {t.group(2)}.", "meaning": meaning, "next": nxt,
                "speech": f"إجمالي {nm.col(t.group(1))} في الداتا كلها {say(t.group(2))}. قارنه بالفترة اللي فاتت أو بهدفك، وشوف ماشي كويس ولا محتاج تتحرك."}
    return {"meaning": "", "next": "", "speech": speech_text(p)}


# ---------- "what you may have missed": insights computed by pandas only, no causes claimed ----------
def _metric_and_group(d: pd.DataFrame, num: pd.DataFrame, why: Optional[Dict]):
    m = (why or {}).get("m")
    if m not in num.columns:
        m = None
        for c in num.columns:
            s = num[c].dropna()
            if s.nunique() > 2 and not (pd.api.types.is_integer_dtype(num[c]) and s.nunique() == len(s)):
                m = c
                break
    g = (why or {}).get("d")
    if g not in d.columns or not (2 <= d[g].nunique() <= 12):
        g = None
        for c in d.columns:
            if c != m and not pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_datetime64_any_dtype(d[c]) and 2 <= d[c].nunique() <= 12:
                g = c
                break
    return m, g


def business_insights(d: pd.DataFrame, why: Optional[Dict], nm: "_Names", limit: int = 2) -> List[Dict]:
    """Facts a owner may not have noticed (concentration, gap between groups, few rows driving the total).
    Every number is computed here with pandas; nothing says why it happens."""
    out = []
    try:
        num = d.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        m, g = _metric_and_group(d, num, why)
        if m is None:
            return []
        mn = nm.col(str(m))
        x = num[m]
        if x.notna().sum() < 20:
            return []
        pairs = [(m, g)] if g is not None else []
        cands = [c for c in num.columns if c != m and num[c].notna().sum() >= 20 and num[c].dropna().nunique() > 2
                 and not (pd.api.types.is_integer_dtype(num[c]) and num[c].dropna().nunique() == num[c].notna().sum())][:2]
        gcands = [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_datetime64_any_dtype(d[c])
                  and 2 <= d[c].nunique() <= 12][:6]
        pairs += [(mm, gg) for mm in [m] + cands for gg in gcands if (mm, gg) != (m, g) and gg != mm]
        for m_, g_ in pairs:
            x_ = num[m_]
            mn_ = nm.col(str(m_))
            if x_.notna().sum() < 20 or not (x_.dropna() >= 0).all() or x_.sum() <= 0:
                continue
            tot = d.assign(_v=x_).groupby(g_, dropna=True)["_v"].sum().sort_values(ascending=False)
            k = len(tot)
            if k >= 2 and tot.sum() > 0 and abs(tot.sum() - x_.sum()) <= 1e-9 * max(1.0, abs(x_.sum())):  # groups must cover every row
                sh = tot / tot.sum() * 100
                top, v = str(sh.index[0]), float(sh.iloc[0])
                rows_pct = float((d[g_] == sh.index[0]).sum() / d[g_].notna().sum() * 100)
                # a big share only matters when the group earns more than its size explains
                if v >= 1.5 * 100 / k and v - rows_pct >= 10:
                    out.append({"score": v / (100 / k), "title": "خطر تركّز",
                                "body": f"«{top}» لوحدها بتمثل {v:.1f}% من إجمالي «{m_}» مع إنها {rows_pct:.1f}% بس من السجلات، من بين {k} {'فئتين' if k == 2 else 'فئات'} في «{g_}» (كل الصفوف داخلة في الحساب).",
                                "chart": {"type": "bars", "title": f"نصيب كل فئة من إجمالي {m_} %", "kind": "pct",
                                          "items": [(str(i), float(t)) for i, t in sh.head(4).items()]},
                                "meaning": "ده خطر وفرصة: لو الفئة دي اتأثرت الإجمالي هيتأثر جامد، ولو حميتها تحمي الجزء الأكبر من الرقم.",
                                "next": "القرار: احمي الفئة دي، وجرّب مجهود صغير على الفئات التانية وقيّس النتيجة.",
                                "speech": f"فئة واحدة بس، {nm.cat(top)}، بتمثل {say(v, True)} من إجمالي {mn_}، مع إنها {say(rows_pct, True)} بس من السجلات. من بين {'فئتين بس' if k == 2 else say(k) + ' فئات'}. "
                                          "القرار: احمي الفئة دي، وجرّب مجهود صغير على الباقي وشوف النتيجة."})
            mean = d.assign(_v=x_).groupby(g_, dropna=True)["_v"].agg(["mean", "count"])
            mean = mean[mean["count"] >= 3].dropna().sort_values("mean", ascending=False)
            if len(mean) >= 2 and mean["mean"].iloc[-1] > 0:
                hi, lo = float(mean["mean"].iloc[0]), float(mean["mean"].iloc[-1])
                gap = (hi - lo) / lo * 100
                if gap >= 15:
                    out.append({"score": min(gap / 30, 3.0), "title": "فرصة تستاهل تتجرب",
                                "body": f"كل سجل في «{mean.index[0]}» بيجيب «{m_}» حوالي {hi:,.1f}، وفي «{mean.index[-1]}» حوالي {lo:,.1f}. يعني «{mean.index[0]}» بتجيب أكتر بنسبة {gap:.1f}% (الفئات اللي فيها 3 سجلات على الأقل).",
                                "chart": {"type": "bars", "title": f"{m_} في السجل الواحد لكل فئة", "kind": "abs",
                                          "items": [(str(i), float(v)) for i, v in mean["mean"].head(4).items()]},
                                "meaning": "فيه فرق كبير بين الفئات. لو قرّبت الأضعف من الأعلى ممكن النتايج تتحسن، وده مش مضمون، تستاهل تتجرب.",
                                "next": "القرار: جرّب على فئة ضعيفة نفس اللي بيشتغل في الأعلى، وقارن النتيجة. الداتا مش بتقول سبب الفرق.",
                                "speech": f"كل سجل في أعلى فئة بيجيب {mn_} حوالي {say(hi)}، وفي أقل فئة حوالي {say(lo)}. يعني الأعلى بتجيب أكتر بنسبة {say(gap, True)}. "
                                          "ده مش مضمون، بس يستاهل تجربة. القرار: جرّب على فئة ضعيفة نفس اللي بيشتغل في الأعلى وقارن النتيجة."})
        xs = x.dropna()
        if len(xs) >= 20 and (xs >= 0).all() and xs.sum() > 0:
            n_top = max(1, int(round(len(xs) * 0.2)))
            share = float(xs.sort_values(ascending=False).head(n_top).sum() / xs.sum() * 100)
            if share >= 50:
                out.append({"score": share / 40, "title": "فين الفلوس متركزة",
                            "body": f"أعلى 20% من السجلات اللي ليها قيمة ({n_top:,} سجل) بتجيب {share:.1f}% من إجمالي «{m}».",
                            "chart": {"type": "stat", "big": f"{share:.0f}%"},
                            "meaning": "الفلوس متركزة في عدد قليل من الصفوف، يعني حمايتهم أهم من أي حاجة تانية.",
                            "next": "القرار: اعرف مين الصفوف دي واحميها، وجرّب تعمل منها أكتر.",
                            "speech": f"أعلى {say(20)} في المية من الصفوف، يعني {say(n_top)} صف، بتجيب {say(share, True)} من إجمالي {mn}. "
                                      "القرار: اعرف مين دول واحميهم، وجرّب تعمل منهم أكتر."})
        if len(xs) >= 20 and xs.sum() > 0 and (xs >= 0).all():
            q1, q3 = xs.quantile(0.25), xs.quantile(0.75)
            hi_cut = q3 + 3 * (q3 - q1)
            big = xs[xs > hi_cut]
            if 1 <= len(big) <= len(xs) * 0.05:
                row_pct, tot_pct = len(big) / len(xs) * 100, float(big.sum() / xs.sum() * 100)
                if tot_pct >= 2 * row_pct:
                    out.append({"score": tot_pct / max(row_pct, 0.1) / 3, "title": "اتأكد قبل ما تقرر",
                                "body": f"{len(big):,} صف بس ({row_pct:.1f}% من الصفوف اللي ليها قيمة) قيمهم بعيدة جدا عن الباقي في «{m}»، وبيمثلوا {tot_pct:.1f}% من الإجمالي.",
                                "chart": {"type": "stat", "big": f"{tot_pct:.0f}%"},
                                "meaning": "شوية صفوف قليلة بتحرك جزء كبير من الإجمالي. لو حقيقية فهي فرصة، ولو غلط فهي بتضلل قراراتك.",
                                "next": "القرار: راجع الصفوف دي قبل ما تبني عليها. لو حقيقية ركّز عليها، ولو غلط صححها.",
                                "speech": f"{say(len(big))} صف بس، يعني {say(row_pct, True)} من الصفوف، قيمهم بعيدة جدا عن الباقي في {mn}. "
                                          f"ومع ذلك بيمثلوا {say(tot_pct, True)} من الإجمالي. القرار: راجعها قبل ما تبني عليها."})
        dc = _date_col(d)
        if dc is not None and (x.dropna() >= 0).all():
            dv = d[dc].dropna()
            per = d.assign(_v=x).dropna(subset=[dc]).groupby(d[dc].dt.to_period("M"))["_v"].sum()
            if len(per) >= 2:  # a partial first or last month would fake a drop: keep only full months
                if dv.min().day > 1:
                    per = per.iloc[1:]
                if dv.max().day < dv.max().days_in_month:
                    per = per.iloc[:-1]
            if len(per) >= 4:
                chg = per.pct_change().replace([np.inf, -np.inf], np.nan).dropna() * 100
                if len(chg) and chg.min() <= -10:
                    wp = chg.idxmin()
                    prev = per.shift(1)[wp]
                    out.append({"score": min(abs(float(chg.min())) / 15, 3.0), "title": "إنذار في الأرقام",
                                "body": f"أكبر هبوط في «{m}» كان في {wp}: إجمالي الشهر نزل {abs(chg.min()):.1f}% عن الشهر اللي قبله ({prev:,.1f} ثم {per[wp]:,.1f}).",
                                "chart": {"type": "bars", "title": f"إجمالي {m} لكل شهر", "kind": "abs",
                                          "items": [(str(i), float(v)) for i, v in per.tail(4).items()]},
                                "meaning": "ده خطر: نقطة هبوط واضحة في الأرقام. الداتا مش بتقول سببه.",
                                "next": "القرار: دوّر على اللي اتغير في الشهر ده، وشوف هل الرقم رجع بعدها قبل ما تقرر.",
                                "speech": f"أكبر هبوط في إجمالي {mn} كان في شهر واحد، نزل {say(abs(chg.min()), True)} عن الشهر اللي قبله. "
                                          "القرار: دوّر على اللي اتغير في الشهر ده، وشوف هل الرقم رجع بعدها."})
    except Exception:  # noqa: BLE001
        logger.warning("insights failed", exc_info=True)
        return []
    out.sort(key=lambda i: -i["score"])
    picked, seen = [], set()
    for i in out:  # one finding per kind first, so two slides are never the same story twice
        if i["title"] not in seen:
            picked.append(i)
            seen.add(i["title"])
    picked += [i for i in out if i not in picked]
    return [{k: v for k, v in i.items() if k != "score"} for i in picked[:limit]]


# ---------- slide specs (no drawing, easy to test) ----------
def _date_col(df: pd.DataFrame):
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().sum() >= 2:
            return c
    return None


def build_slides(df: pd.DataFrame, story: Dict, why: Optional[Dict] = None) -> List[Dict]:
    """Slide specs: title, one per story point (with a chart spec when the data has one), closing."""
    if not isinstance(story, dict) or not story.get("points"):
        return []
    from helper.auto_briefing import _changes, _top_kpis
    d = df.reset_index(drop=True)
    num = d.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    top = _top_kpis(num, _changes(d, num))
    date = _date_col(d)
    slides = [{"kind": "title", "title": story.get("title", ""), "body": story.get("opening", ""), "chart": None}]
    nm = _Names(d.columns)
    for ins in business_insights(d, why, nm, limit=2):  # the finding the owner probably missed leads
        slides.append({"kind": "point", **ins})
    weak = ({f"{abs(float(x['delta'])):,.2f}" for x in (why or {}).get("items", [])}
            if why and why.get("mode") != "temporal" else set())  # row-halves "why": found by its number, since the model may reword the text

    def _weak(p):
        return ("لو سألنا ليه" in p and "مش تغيّر زمني" in p) or any(w in p for w in weak)
    pts = [p for p in story["points"] if not _weak(p)]  # row-halves comparison is weak for an owner
    for i, p in enumerate(pts or story["points"], 1):
        chart = None
        if "أكبر التغيرات" in p and top:
            if len(top) == 1 and date:
                c, pct = top[0]
                v = d.dropna(subset=[date, c])
                v = v.iloc[np.argsort(v[date].to_numpy(), kind="stable")]
                if len(v) >= 2:
                    chart = {"type": "first_last", "name": str(c), "first": float(v[c].iloc[0]), "last": float(v[c].iloc[-1]),
                             "d0": v[date].iloc[0].strftime("%Y-%m-%d"), "d1": v[date].iloc[-1].strftime("%Y-%m-%d"), "pct": pct}
            else:
                chart = {"type": "bars", "title": "التغيّر % من أول قيمة لآخر قيمة", "kind": "pct", "items": [(str(c), v) for c, v in top]}
        elif "لو سألنا ليه" in p and why and why.get("items"):
            chart = {"type": "bars", "title": f"أكبر تأثير على {why.get('m', '')}", "kind": "abs",
                     "items": [(str(x["category"]), float(x["delta"])) for x in why["items"]]}
        elif i == 1:
            chart = {"type": "donut", "a": int(num.shape[1]), "b": int(d.shape[1] - num.shape[1]), "la": "رقمي", "lb": "أخرى"}
        else:
            m = re.search(_NUM_RE, p)
            if m:
                chart = {"type": "stat", "big": m.group(0)}
        sc = _script(i, p, nm, d)
        slides.append({"kind": "point", "title": f"النقطة {i}", "body": sc.get("body", p), "chart": chart,
                       "meaning": sc["meaning"], "next": sc["next"], "speech": sc["speech"]})
    slides.append({"kind": "closing", "title": "الخلاصة", "body": story.get("closing", ""), "chart": None})
    for s in slides:
        if s["kind"] == "title":
            s["speech"] = "أهلا. تعالى نبص على الداتا بتاعتك، ونشوف الأرقام معناها إيه لشغلك."
        elif s["kind"] == "closing":
            s["speech"] = ("وفي الآخر. السؤال اللي يستاهل تكمله هو المكتوب على الشاشة. اسأله للتطبيق دلوقتي وشوف الإجابة." if "«" in s["body"]
                           else "ده أهم اللي ظهر. وتقدر تكمل بأسئلة أعمق من التطبيق.")
    return [s for s in slides if s["body"]]


# ---------- drawing ----------
def _font(size: float, weight: int = 500):
    from PIL import ImageFont
    f = ImageFont.truetype(FONT_PATH, int(size * S))
    try:
        f.set_variation_by_axes([weight, 0])
    except Exception:  # variable fonts unsupported by this FreeType build: default weight
        pass
    return f


def _raqm() -> bool:
    from PIL import features
    return bool(features.check("raqm"))


def _shape(t: str) -> str:
    if _raqm():
        return t
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(t))


def _text(d, x, y, t, size, fill=FG, weight=500, anchor="ra"):
    kw = {"direction": "rtl", "language": "ar"} if _raqm() else {}
    d.text((x * S, y * S), _shape(str(t)), font=_font(size, weight), fill=fill, anchor=anchor, **kw)


def _wrap(t: str, size: float, max_w: float, weight: int = 500) -> List[str]:
    f, lines, cur = _font(size, weight), [], ""
    for word in t.split():
        c = (cur + " " + word).strip()
        if f.getlength(_shape(c)) / S <= max_w or not cur:
            cur = c
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def _gradient():
    from PIL import Image
    a = np.linspace(0, 1, H * S)[:, None, None]
    arr = (np.array(BG1) * (1 - a) + np.array(BG2) * a).astype("uint8")
    return Image.fromarray(np.repeat(arr, W * S, axis=1)).convert("RGB")


def _rr(d, box, r, fill):
    d.rounded_rectangle([v * S for v in box], r * S, fill=fill)


def _chart(d, box, c: Dict):
    x0, y0, x1, y1 = box
    _rr(d, box, 24, CARD)
    t = c["type"]
    if t == "first_last":
        _text(d, x1 - 28, y0 + 20, f"{c['name'][:24]}: أول قيمة وآخر قيمة حسب التاريخ", 24, MUT)
        top, bot = y0 + 170, y1 - 150
        m = max(abs(c["first"]), abs(c["last"])) or 1
        up = c["pct"] >= 0
        for i, (lab, v, dt, col) in enumerate((("أول قيمة", c["first"], c["d0"], MUT), ("آخر قيمة", c["last"], c["d1"], UP if up else DOWN))):
            bx = x1 - 120 - i * 250
            bh = max((bot - top) * abs(v) / m, 6)
            _rr(d, (bx - 160, bot - bh, bx, bot), 14, col)
            _text(d, bx - 80, bot - bh - 70, f"{v:,.0f}", 40, FG, 800, anchor="ma")
            _text(d, bx - 80, bot + 14, lab, 26, FG, 600, anchor="ma")
            _text(d, bx - 80, bot + 52, dt, 20, MUT, anchor="ma")
        _text(d, (x0 + x1) / 2, y1 - 70, f"{'زيادة' if up else 'نقص'} {abs(c['pct']):.1f}%", 34, UP if up else DOWN, 800, anchor="ma")
    elif t == "bars":
        _text(d, x1 - 28, y0 + 20, c["title"][:40], 24, MUT)
        items = c["items"][:5]
        n = len(items)
        top = y0 + 85
        row = (y1 - 30 - top) / n
        m = max(abs(v) for _, v in items) or 1
        for i, (lab, v) in enumerate(items):
            cy = top + row * i + row / 2
            bw = max((x1 - x0 - 330) * abs(v) / m, 8)
            bx1 = x1 - 200
            _text(d, x1 - 28, cy - 18, lab if len(lab) <= 11 else lab[:10] + "…", 24, FG, 600)
            _rr(d, (bx1 - bw, cy - 20, bx1, cy + 20), 10, UP if v >= 0 else DOWN)
            val = f"{abs(v):.1f}%" if c["kind"] == "pct" else f"{abs(v):,.0f}"
            _text(d, bx1 - bw - 14, cy - 17, val + (" نقص" if v < 0 else ""), 24, FG, 700, anchor="ra")
    elif t == "donut":
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 10
        R = min(x1 - x0, y1 - y0) / 2 - 70
        a, b = c["a"], c["b"]
        tot = (a + b) or 1
        bb = [(cx - R) * S, (cy - R) * S, (cx + R) * S, (cy + R) * S]
        d.pieslice(bb, -90, -90 + 360 * a / tot, fill=ACC)
        d.pieslice(bb, -90 + 360 * a / tot, 270, fill=ACC2)
        r2 = R * 0.62
        d.ellipse([(cx - r2) * S, (cy - r2) * S, (cx + r2) * S, (cy + r2) * S], fill=CARD)
        _text(d, cx, cy - 26, str(a + b), 48, FG, 700, anchor="ma")
        _text(d, cx, y1 - 52, f"{c['la']}: {a}   |   {c['lb']}: {b}", 22, MUT, anchor="ma")
    elif t == "stat":
        _text(d, (x0 + x1) / 2, (y0 + y1) / 2 - 50, c["big"], 80, ACC, 800, anchor="ma")


def render_slide(slide: Dict, idx: int, total: int):
    """Return a PIL image (W x H) for a slide spec."""
    from PIL import Image, ImageDraw
    img = _gradient()
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W * S, 8 * S], fill=ACC)
    for i in range(total):
        cx = 70 + 26 * i
        d.ellipse([cx * S, (H - 48) * S, (cx + 14) * S, (H - 34) * S], fill=ACC if i == idx else (60, 72, 120))
    if slide["kind"] == "title":
        _text(d, W - 90, 230, slide["title"], 78, FG, 800)
        _text(d, W - 90, 360, slide["body"], 38, MUT, 500)
        d.rounded_rectangle([(W - 310) * S, 440 * S, (W - 90) * S, 448 * S], 4 * S, fill=ACC)
    elif slide["kind"] == "closing":
        _text(d, W - 70, 48, slide["title"], 46, ACC, 800)
        y = 230
        for line in _wrap(slide["body"], 44, W - 200, 600)[:5]:
            _text(d, W - 90, y, line, 44, FG, 600)
            y += 74
    else:
        _text(d, W - 70, 48, slide["title"], 46, ACC, 800)
        chart = slide.get("chart")
        text_w = 520 if chart else W - 160
        if chart:
            _chart(d, (60, 140, 640, 640), chart)
        y = 175
        extras = [(lab + slide[k], col) for lab, k, col in (("معناها: ", "meaning", ACC2), ("بعد كده: ", "next", ACC)) if slide.get(k)]
        limit_y = H - 70
        for bs, es in ((32, 28), (30, 26), (28, 24), (26, 22), (24, 20), (22, 18)):  # shrink until ALL text fits: never cut a sentence
            if not extras:
                bs = 34
            blines = _wrap(slide["body"], bs, text_w, 500)
            elines = [(ln, c) for t_, c in extras for ln in _wrap(t_, es, text_w, 500)]
            need = 175 + len(blines) * (bs + 20) + (14 + len(elines) * (es + 16) if elines else 0)
            if need <= limit_y or bs == 22:
                break
        y = 175
        for line in blines:
            _text(d, W - 70, y, line, bs, FG, 500)
            y += bs + 20
        if elines:
            y += 14
            for ln, c in elines:
                _text(d, W - 70, y, ln, es, c, 500)
                y += es + 16
    return img.resize((W, H), Image.LANCZOS)


# ---------- voice ----------
def _edge_once(text: str, out: str, voice: str) -> bool:
    import edge_tts
    err = []

    def run():
        try:
            asyncio.run(edge_tts.Communicate(text, voice, rate=RATE, pitch=PITCH).save(out))
        except Exception as e:  # noqa: BLE001
            err.append(e)

    t = threading.Thread(target=run)  # own thread = own event loop, safe inside Streamlit
    t.start()
    t.join(45)
    return not err and not t.is_alive() and os.path.exists(out) and os.path.getsize(out) > 0


def edge_tts_narrate(text: str, out: str) -> None:
    """Narrate via the edge-tts cloud service ONLY (male Egyptian voice, then the female one of the same service).
    The text leaves the machine. Raises if the service gives no audio; never falls back to another vendor."""
    for voice, tries in ((VOICES[0], 3), (VOICES[1], 2)):
        for _ in range(tries):
            try:
                if _edge_once(text, out, voice):
                    return
            except Exception:  # noqa: BLE001
                logger.warning("edge-tts failed", exc_info=True)
            time.sleep(1)
    raise VideoError("narration service returned no audio")


def default_tts(text: str, out: str) -> None:
    """edge-tts first, gTTS if edge gives nothing. Both are external services (the text leaves the machine)."""
    try:
        edge_tts_narrate(text, out)
        return
    except Exception:  # noqa: BLE001
        logger.warning("edge-tts failed, trying gTTS", exc_info=True)
    from gtts import gTTS
    gTTS(text, lang="ar").save(out)


# ---------- script written by the model, grounded only on the verified facts, guarded ----------
MAX_SECONDS = 90.0
_NUMWORDS = set(_ONES[2:]) | set(_TENS.values()) | set(_HUND.values()) | {"ألف", "آلاف", "ألفين", "مليون", "مليونين"}
_JARGON = ("متوسط", "mean", "average", "median", "وسيط", "انحراف", "بسبب", "لأن", "مضمون الربح", "هتكسب")
_DIG = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _nums_in(t: str) -> List[str]:
    return re.findall(r"\d[\d,]*(?:\.\d+)?", str(t).translate(_DIG))


def _line_ok(line: str, facts: str, cap_words: int) -> bool:
    """Every number must be one of the slide's verified numbers (or that number rounded); no new facts, no jargon."""
    if not line or re.search(r"[A-Za-z]", line) or len(line.split()) > cap_words:
        return False
    if any(w in line for w in _JARGON) or any(tok.strip("،.؟!:") in _NUMWORDS for tok in line.split()):
        return False
    fv = [float(n.replace(",", "").rstrip(".")) for n in _nums_in(facts)]
    for n in _nums_in(line):
        n = n.replace(",", "").rstrip(".")
        dec = len(n.split(".")[1]) if "." in n else 0
        if not any(abs(float(n) - round(v, dec)) < 1e-9 for v in fv):
            return False
    return True


def _facts_text(slide: Dict) -> str:
    t = " ".join(str(slide.get(k, "")) for k in ("body", "meaning", "next"))
    return re.sub(r"«[^»]*[A-Za-z][^»]*»", "المؤشر المعروض", t)  # Latin names are on screen, the voice should not spell them


def llm_script(slides: List[Dict], llm_client: Callable[[str], str]) -> Optional[List[str]]:
    """Ask the model for one spoken line per slide, from the verified facts only. Lines that fail the guard come back as None (that slide keeps its templated voice); None if nothing usable."""
    try:
        n = len(slides)
        cap = max(14, int((MAX_SECONDS - n * 1.5 - 4) * 1.8 / n))
        facts = [_facts_text(x) for x in slides]
        prompt = ("إنت بتكتب سكريبت فيديو قصير بالعامية المصرية لصاحب بيزنس، بلغة بسيطة من غير أي مصطلحات إحصاء. "
                  "اتكلم عن الفرصة أو الخطر والقرار اللي يتاخد. اعتمد بس على الحقائق اللي تحت: ممنوع تضيف رقم أو سبب أو وعد بربح مش مكتوب فيها. "
                  "اكتب الأرقام بالأرقام زي ما هي، وما تكتبش أسماء أعمدة بالإنجليزي. "
                  f"ارجع {n} سطر بالظبط، سطر لكل شريحة بالترتيب، بدون ترقيم، وكل سطر أقصاه {cap} كلمة.\n"
                  + "\n".join(f"{i + 1}) {('افتتاحية قصيرة' if x['kind'] == 'title' else 'خاتمة قصيرة تدعو صاحب البيزنس يسأل التطبيق السؤال المكتوب على الشاشة (ممنوع تطلب منه يتواصل مع حد)' if x['kind'] == 'closing' else facts[i])}"
                                for i, x in enumerate(slides)))
        lines = [ln.strip() for ln in str(llm_client(prompt)).splitlines() if ln.strip()]
        lines = [re.sub(r"^\d+[).\-]\s*", "", ln) for ln in lines]
        if len(lines) != n:
            logger.warning("model script rejected: %d lines for %d slides", len(lines), n)
            return None
        out: List[Optional[str]] = []
        for i, (ln, x) in enumerate(zip(lines, slides)):
            ok = _line_ok(ln, facts[i] if x["kind"] == "point" else "", cap)
            if not ok:
                logger.warning("model line %d rejected by the guard, that slide keeps the templated voice", i)
            out.append(ln if ok else None)
        return out if any(out) else None
    except Exception:  # noqa: BLE001
        logger.warning("model script failed, using the templated one", exc_info=True)
        return None


def _fit(durs: List[float], keep_last: int, order: List[int], limit: float = MAX_SECONDS) -> List[int]:
    """Indices of slides to keep so the total stays within limit: drop the lowest-priority slides first (never first or last)."""
    keep = list(range(len(durs)))
    for i in order:
        if sum(durs[k] for k in keep) <= limit:
            break
        if i in keep and i not in (0, len(durs) - 1):
            keep.remove(i)
    return keep


# ---------- video ----------
def _probe_duration(ff: str, path: str) -> float:
    probe = shutil.which("ffprobe") or ff.replace("ffmpeg", "ffprobe")
    out = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=30)
    return float(out.stdout.strip())


def _silent_seconds(text: str) -> float:
    return max(4.0, min(14.0, 1.5 + 0.45 * len(text.split())))


_INSIGHT_TITLES = {"خطر تركّز", "فرصة تستاهل تتجرب", "فين الفلوس متركزة", "اتأكد قبل ما تقرر", "إنذار في الأرقام"}


def make_story_video(df: pd.DataFrame, story: Dict, why: Optional[Dict] = None, tts: Optional[TTS] = None,
                     llm_client: Optional[Callable[[str], str]] = None) -> Dict:
    """Return {"ok": True, "bytes": mp4, "slides": n} or {"ok": False, "error": reason}. Never raises."""
    try:
        slides = build_slides(df, story, why)
        if not slides:
            return {"ok": False, "error": "no story"}
        ff = shutil.which("ffmpeg")
        if not ff:
            return {"ok": False, "error": "ffmpeg is not installed"}
        if not os.path.exists(FONT_PATH):
            return {"ok": False, "error": "font file is missing"}
        script = "template"
        if llm_client is not None and tts is not None:
            lines = llm_script(slides, llm_client)
            if lines:
                used = 0
                for sl, ln in zip(slides, lines):
                    if ln:
                        sl["speech"] = speech_text(ln)
                        used += 1
                script = f"model ({used}/{len(slides)} slides)"
        with tempfile.TemporaryDirectory() as tmp:
            durs, mp3s = [], []
            for i, s in enumerate(slides):
                mp3 = os.path.join(tmp, f"s{i}.mp3")
                if tts is None:
                    durs.append(_silent_seconds(s["speech"]))
                else:
                    tts(s["speech"], mp3)
                    if not os.path.exists(mp3) or os.path.getsize(mp3) == 0:
                        raise VideoError("voice file is empty")
                    durs.append(_probe_duration(ff, mp3) + 1.0)
                mp3s.append(mp3)
            # hard cap: drop story slides (insights last, then the later points) until the video fits
            order = sorted(range(1, len(slides) - 1), key=lambda k: (slides[k]["title"] in _INSIGHT_TITLES, -k))
            keep = _fit(durs, 0, order)
            segs = []
            for n_, i in enumerate(keep):
                s = slides[i]
                png, mp3, seg = os.path.join(tmp, f"s{i}.png"), mp3s[i], os.path.join(tmp, f"s{i}.mp4")
                render_slide(s, n_, len(keep)).save(png)
                dur = durs[i]
                ain = ["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono"] if tts is None else ["-i", mp3]
                fc = (f"[0:v]fps=15,fade=t=in:d=0.5,fade=t=out:st={dur - 0.5:.2f}:d=0.5[v];"
                      f"[1:a]adelay=500|500,apad,atrim=0:{dur:.2f},afade=t=out:st={dur - 0.4:.2f}:d=0.4[a]")
                r = subprocess.run([ff, "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur:.2f}", "-i", png, *ain,
                                    "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast",
                                    "-tune", "stillimage", "-crf", "26", "-pix_fmt", "yuv420p", "-c:a", "aac", seg],
                                   capture_output=True, text=True, timeout=120)
                if r.returncode != 0 or not os.path.exists(seg):
                    raise VideoError("ffmpeg failed on a slide: " + r.stderr[-200:])
                segs.append(seg)
            lst = os.path.join(tmp, "list.txt")
            with open(lst, "w") as fh:
                fh.write("".join(f"file '{p}'\n" for p in segs))
            out = os.path.join(tmp, "story.mp4")
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                                "-movflags", "+faststart", out], capture_output=True, text=True, timeout=120)
            if r.returncode != 0 or not os.path.exists(out):
                raise VideoError("ffmpeg concat failed: " + r.stderr[-200:])
            logger.warning("story video: script=%s slides=%d seconds=%.1f", script, len(keep), sum(durs[k] for k in keep))
            with open(out, "rb") as fh:
                return {"ok": True, "bytes": fh.read(), "slides": len(keep), "seconds": round(sum(durs[k] for k in keep), 1), "script": script}
    except Exception as e:  # noqa: BLE001
        logger.warning("story video failed", exc_info=True)
        return {"ok": False, "error": str(e)[:200]}
