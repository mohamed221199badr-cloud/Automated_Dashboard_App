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
    for i, p in enumerate(story["points"], 1):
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
        slides.append({"kind": "point", "title": f"النقطة {i}", "body": p, "chart": chart})
    slides.append({"kind": "closing", "title": "الخلاصة", "body": story.get("closing", ""), "chart": None})
    for s in slides:
        s["speech"] = speech_text(f"{s['title']}. {s['body']}" if s["kind"] == "title" else s["body"])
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
            _text(d, x1 - 28, cy - 18, lab[:16], 26, FG, 600)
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
        for line in _wrap(slide["body"], 34, text_w, 500)[:9]:
            _text(d, W - 70, y, line, 34, FG, 500)
            y += 56
    return img.resize((W, H), Image.LANCZOS)


# ---------- voice ----------
def _edge_once(text: str, out: str, voice: str) -> bool:
    import edge_tts
    err = []

    def run():
        try:
            asyncio.run(edge_tts.Communicate(text, voice, rate=RATE).save(out))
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


# ---------- video ----------
def _probe_duration(ff: str, path: str) -> float:
    probe = shutil.which("ffprobe") or ff.replace("ffmpeg", "ffprobe")
    out = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=30)
    return float(out.stdout.strip())


def _silent_seconds(text: str) -> float:
    return max(4.0, min(14.0, 1.5 + 0.45 * len(text.split())))


def make_story_video(df: pd.DataFrame, story: Dict, why: Optional[Dict] = None, tts: Optional[TTS] = None) -> Dict:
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
        with tempfile.TemporaryDirectory() as tmp:
            segs = []
            for i, s in enumerate(slides):
                png, mp3, seg = (os.path.join(tmp, f"s{i}.{e}") for e in ("png", "mp3", "mp4"))
                render_slide(s, i, len(slides)).save(png)
                if tts is None:
                    dur = _silent_seconds(s["speech"])
                    ain = ["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono"]
                else:
                    tts(s["speech"], mp3)
                    if not os.path.exists(mp3) or os.path.getsize(mp3) == 0:
                        raise VideoError("voice file is empty")
                    dur = _probe_duration(ff, mp3) + 1.0
                    ain = ["-i", mp3]
                fc = (f"[0:v]fps=25,fade=t=in:d=0.5,fade=t=out:st={dur - 0.5:.2f}:d=0.5[v];"
                      f"[1:a]adelay=500|500,apad,atrim=0:{dur:.2f},afade=t=out:st={dur - 0.4:.2f}:d=0.4[a]")
                r = subprocess.run([ff, "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur:.2f}", "-i", png, *ain,
                                    "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p", "-c:a", "aac", seg], capture_output=True, text=True, timeout=120)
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
            with open(out, "rb") as fh:
                return {"ok": True, "bytes": fh.read(), "slides": len(slides)}
    except Exception as e:  # noqa: BLE001
        logger.warning("story video failed", exc_info=True)
        return {"ok": False, "error": str(e)[:200]}
