import os
import shutil

import pandas as pd
import pytest

from helper import story_video as sv
from helper.data_story import build_story


def _dated():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01", "2024-04-01"]),
        "a": [150.0, 100.0, 120.0, 200.0],
        "region": ["x", "y", "x", "y"],
    })


def _why():
    return {"m": "a", "d": "region", "mode": "temporal", "items": [{"category": "x", "delta": 1234.5, "pct": 3.0}]}


def test_numbers_are_spoken_in_arabic_words():
    assert sv.speak_number("180") == "مية وتمانين"
    assert sv.speak_number("7.7%") == "سبعة فاصلة سبعة في المية"
    assert sv.speak_number("1,741.00") == "ألف وسبعمية وواحد وأربعين"
    assert sv.speak_number("+49") == "زائد تسعة وأربعين"
    assert sv.speak_number("-3") == "ناقص تلاتة"
    assert "2" not in sv.speech_text("في 2 صف و«a» زاد 12.5%") and "«" not in sv.speech_text("«a»")


def test_slide_specs_follow_story_and_data():
    df = _dated()
    st = build_story(df, _why())
    slides = sv.build_slides(df, st, _why())
    assert slides[0]["kind"] == "title" and slides[-1]["kind"] == "closing"
    charts = [s["chart"]["type"] for s in slides if s["chart"]]
    assert {"donut", "first_last", "bars"} <= set(charts)
    fl = next(s["chart"] for s in slides if s["chart"] and s["chart"]["type"] == "first_last")
    assert (fl["first"], fl["last"]) == (100.0, 200.0) and fl["pct"] == 100.0  # by date, not by row order
    assert all(s["speech"] and not any(ch.isdigit() for ch in s["speech"]) for s in slides)


def test_no_date_means_no_change_chart():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 50.0], "g": list("ababa")})
    slides = sv.build_slides(df, build_story(df))
    assert all(not s["chart"] or s["chart"]["type"] != "first_last" for s in slides)


def test_empty_story_gives_no_slides():
    assert sv.build_slides(_dated(), {}) == [] and sv.build_slides(_dated(), None) == []


def test_render_slide_returns_full_size_image():
    df = _dated()
    for s in sv.build_slides(df, build_story(df, _why()), _why()):
        img = sv.render_slide(s, 0, 5)
        assert img.size == (sv.W, sv.H)


def test_make_video_reports_missing_ffmpeg(monkeypatch):
    monkeypatch.setattr(sv.shutil, "which", lambda name: None)
    r = sv.make_story_video(_dated(), build_story(_dated()))
    assert r["ok"] is False and "ffmpeg" in r["error"]


def test_make_video_reports_voice_failure_without_raising():
    def boom(text, out):
        raise RuntimeError("no internet")
    r = sv.make_story_video(_dated(), build_story(_dated()), tts=boom)
    assert r["ok"] is False and r["error"]


def test_make_video_never_raises_on_garbage():
    for bad in (None, 5):
        assert sv.make_story_video(bad, {"points": ["x"]})["ok"] is False
    assert sv.make_story_video(_dated(), None)["ok"] is False


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_make_video_end_to_end_with_fake_voice(tmp_path):
    def fake_tts(text, out):  # 1 s of silence as mp3-compatible audio via ffmpeg
        import subprocess
        subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono",
                        "-t", "1", "-c:a", "libmp3lame", out], check=True)
    df = _dated()
    r = sv.make_story_video(df, build_story(df, _why()), _why(), tts=fake_tts)
    assert r["ok"] is True and r["slides"] >= 5 and r["bytes"][4:8] == b"ftyp"


def test_default_is_silent_and_makes_no_external_call(monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    monkeypatch.setattr(sv, "_edge_once", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    df = _dated()
    r = sv.make_story_video(df, build_story(df, _why()), _why())
    assert r["ok"] is True and r["bytes"][4:8] == b"ftyp"


def test_edge_narration_alone_raises_without_audio(monkeypatch, tmp_path):
    monkeypatch.setattr(sv, "_edge_once", lambda *a, **k: False)
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    import sys
    monkeypatch.setitem(sys.modules, "gtts", None)  # any import of gTTS would fail loudly
    with pytest.raises(sv.VideoError):
        sv.edge_tts_narrate("مرحبا", str(tmp_path / "a.mp3"))


def test_default_tts_edge_then_gtts(monkeypatch, tmp_path):
    monkeypatch.setattr(sv, "_edge_once", lambda *a, **k: False)
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    calls = []

    class FakeG:
        def __init__(self, text, lang):
            calls.append((text, lang))

        def save(self, path):
            open(path, "wb").write(b"x")
    import gtts
    monkeypatch.setattr(gtts, "gTTS", FakeG)
    out = str(tmp_path / "a.mp3")
    sv.default_tts("synthetic text", out)
    assert calls == [("synthetic text", "ar")] and os.path.exists(out)


def _skewed():
    import numpy as np
    rng = np.random.default_rng(1)
    g = rng.choice(list("ABCD"), 400, p=[0.7, 0.1, 0.1, 0.1])
    v = np.where(g == "A", rng.uniform(80, 120, 400), rng.uniform(5, 15, 400)).round(2)
    return pd.DataFrame({"grp": g, "amount": v})


def test_insights_are_computed_from_data_and_claim_no_cause():
    df = _skewed()
    ins = sv.business_insights(df, None, sv._Names())
    assert ins and all(i["meaning"] and i["next"] and i["speech"] for i in ins)
    top_share = df.groupby("grp")["amount"].sum().max() / df["amount"].sum() * 100
    conc = [i for i in ins if "لوحدها" in i["body"]]
    assert conc and f"{top_share:.1f}%" in conc[0]["body"]
    assert all(w not in i["body"] + i["speech"] for i in ins for w in ("بسبب", "لأن", "عشان كده", "علشان كده"))


def test_no_insight_when_data_is_even_or_has_no_groups():
    import numpy as np
    rng = np.random.default_rng(2)
    even = pd.DataFrame({"grp": list("ABCD") * 50, "amount": rng.uniform(10, 11, 200)})
    assert sv.business_insights(even, None, sv._Names()) == []
    assert sv.business_insights(pd.DataFrame({"t": ["a", "b"]}), None, sv._Names()) == []


def test_spoken_script_has_no_digits_and_no_latin_names():
    df = _skewed().rename(columns={"amount": "Total_Amount"})
    slides = sv.build_slides(df, build_story(df))
    for s in slides:
        assert not any(ch.isdigit() for ch in s["speech"])
        assert not __import__("re").search("[A-Za-z]", s["speech"])
    assert any("المؤشر" in s["speech"] for s in slides)


def test_say_rounds_like_a_person():
    assert sv.say("4646") == "حوالي أربعة آلاف وستمية"
    assert sv.say("7.7", True) == "سبعة فاصلة سبعة في المية"
    assert sv.say("15.49") == "حوالي خمستاشر"  # rounded, so it says so
    assert sv.say("54.3", True) == "حوالي أربعة وخمسين في المية"
    assert sv.say("180") == "مية وتمانين"


def test_story_point_three_skips_flags_and_ids():
    df = pd.DataFrame({"flag": [0, 1] * 10, "id": range(20), "amount": [float(i % 7) + 1.5 for i in range(20)]})
    st = build_story(df)
    assert "«amount»" in " ".join(st["points"]) and "«flag»" not in " ".join(st["points"])
    only_flag = pd.DataFrame({"flag": [0, 1] * 10, "g": list("ab") * 10})
    assert "مجموعه" not in " ".join(build_story(only_flag)["points"])


def test_outlier_insight_quantifies_impact():
    import numpy as np
    rng = np.random.default_rng(5)
    v = rng.uniform(10, 20, 200)
    v[:3] = 5000.0
    df = pd.DataFrame({"amount": v})
    ins = sv.business_insights(df, None, sv._Names())
    o = [i for i in ins if "بعيدة جدا" in i["body"]]
    assert o and "3 صف" in o[0]["body"]
    share = v[:3].sum() / v.sum() * 100
    assert f"{share:.1f}%" in o[0]["body"]


def test_trend_break_finds_the_biggest_monthly_drop():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=150, freq="D")})
    df["amount"] = 100.0 + (df.index % 5)
    df.loc[df["date"].dt.month == 3, "amount"] = 40.0 + (df.index % 5)[df["date"].dt.month == 3]
    ins = sv.business_insights(df, None, sv._Names())
    t = [i for i in ins if "أكبر هبوط" in i["body"]]
    per = df.groupby(df["date"].dt.to_period("M"))["amount"].sum()
    drop = abs(per.pct_change().min() * 100)
    assert t and "2024-03" in t[0]["body"] and f"{drop:.1f}%" in t[0]["body"]


def test_insight_slides_lead_the_video():
    df = _skewed()
    slides = sv.build_slides(df, build_story(df))
    assert slides[1]["title"] in ("خطر تركّز", "فرصة تستاهل تتجرب", "فين الفلوس متركزة", "اتأكد قبل ما تقرر", "إنذار في الأرقام")


def test_every_insight_names_a_decision_and_promises_no_gain():
    for df in (_skewed(), _dated_big()):
        for i in sv.business_insights(df, None, sv._Names(), limit=5):
            assert "القرار" in i["next"] and "القرار" in i["speech"]
            assert "هتزيد" not in i["speech"] + i["meaning"] and "أكيد" not in i["speech"]


def _dated_big():
    d = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=150, freq="D")})
    d["amount"] = 100.0 + (d.index % 5)
    d.loc[d["date"].dt.month == 3, "amount"] -= 60
    return d


# ---------- accuracy: every shown and spoken figure is recomputed independently (plain python, no groupby) ----------
import re as _re


def _figs(text):
    return [float(x.replace(",", "")) for x in _re.findall(r"\d[\d,]*(?:\.\d+)?", text.replace("«", " ").replace("»", " "))]


def _has(body, v, nd):
    return any(abs(f - v) < 10 ** -nd / 2 + 1e-9 for f in _figs(body))


def test_accuracy_concentration_gap_and_pareto_recomputed_by_hand():
    df = _skewed()
    rows = list(zip(df["grp"], df["amount"]))
    tot = {}
    cnt = {}
    for g, v in rows:
        tot[g] = tot.get(g, 0.0) + v
        cnt[g] = cnt.get(g, 0) + 1
    grand = sum(v for _, v in rows)
    top = max(tot, key=tot.get)
    share = tot[top] / grand * 100
    means = {g: tot[g] / cnt[g] for g in tot}
    hi, lo = max(means.values()), min(means.values())
    gap = (hi - lo) / lo * 100
    ins = {i["title"]: i for i in sv.business_insights(df, None, sv._Names(), limit=5)}
    c = ins["خطر تركّز"]
    assert top in c["body"] and _has(c["body"], share, 1) and _has(c["body"], len(tot), 0)
    assert sv.say(share, True) in c["speech"] and sv.say(len(tot)) in c["speech"]
    g_ = ins["فرصة تستاهل تتجرب"]
    assert _has(g_["body"], hi, 1) and _has(g_["body"], lo, 1) and _has(g_["body"], gap, 1)
    assert sv.say(hi) in g_["speech"] and sv.say(lo) in g_["speech"] and sv.say(gap, True) in g_["speech"]
    pdf = pd.DataFrame({"amount": [1000.0] * 30 + [10.0 + (i % 7) for i in range(170)]})
    ordered = sorted(pdf["amount"], reverse=True)
    n_top = int(round(len(ordered) * 0.2))
    pareto = sum(ordered[:n_top]) / sum(ordered) * 100
    p_ = {i["title"]: i for i in sv.business_insights(pdf, None, sv._Names(), limit=5)}["فين الفلوس متركزة"]
    assert _has(p_["body"], pareto, 1) and _has(p_["body"], n_top, 0) and sv.say(pareto, True) in p_["speech"]
    assert [round(v, 1) for _, v in c["chart"]["items"]] == [round(tot[k] / grand * 100, 1) for k in sorted(tot, key=tot.get, reverse=True)[:4]]


def test_accuracy_outlier_and_trend_recomputed_by_hand():
    import numpy as np
    rng = np.random.default_rng(5)
    v = rng.uniform(10, 20, 200)
    v[:3] = 5000.0
    df = pd.DataFrame({"amount": v})
    xs = sorted(v)
    q1, q3 = float(np.percentile(xs, 25)), float(np.percentile(xs, 75))
    big = [a for a in v if a > q3 + 3 * (q3 - q1)]
    o = [i for i in sv.business_insights(df, None, sv._Names()) if "بعيدة جدا" in i["body"]][0]
    assert _has(o["body"], len(big), 0) and _has(o["body"], len(big) / len(v) * 100, 1) and _has(o["body"], sum(big) / sum(v) * 100, 1)
    assert sv.say(sum(big) / sum(v) * 100, True) in o["speech"]
    d = _dated_big()
    month = {}
    for t, a in zip(d["date"], d["amount"]):
        month[(t.year, t.month)] = month.get((t.year, t.month), 0.0) + a
    keys = sorted(month)[:-1]  # last month is partial (ends May 29), must be ignored
    drops = {k2: (month[k2] - month[k1]) / month[k1] * 100 for k1, k2 in zip(keys, keys[1:])}
    worst = min(drops, key=drops.get)
    t = [i for i in sv.business_insights(d, None, sv._Names()) if "أكبر هبوط" in i["body"]][0]
    assert f"{worst[0]}-{worst[1]:02d}" in t["body"] and _has(t["body"], abs(drops[worst]), 1)
    assert sv.say(abs(drops[worst]), True) in t["speech"]


def test_partial_last_month_never_creates_a_fake_drop():
    d = pd.DataFrame({"date": pd.date_range("2024-01-01", "2024-05-05", freq="D")})
    d["amount"] = 100.0 + (d.index % 5)
    assert not [i for i in sv.business_insights(d, None, sv._Names()) if "أكبر هبوط" in i["body"]]


def test_findings_are_dropped_when_data_cannot_support_them():
    df = _skewed()
    df.loc[:4, "grp"] = None  # rows without a group: shares would not cover the total, so no concentration claim
    assert not [i for i in sv.business_insights(df, None, sv._Names(), limit=5) if "لوحدها" in i["body"]]
    small = _skewed().head(10)
    assert sv.business_insights(small, None, sv._Names(), limit=5) == []
    neg = _skewed()
    neg["amount"] = neg["amount"] - 50
    assert not [i for i in sv.business_insights(neg, None, sv._Names(), limit=5) if "لوحدها" in i["body"] or "20%" in i["body"]]


def test_story_point_speech_uses_the_same_figures_as_the_text():
    df = _dated()
    st = build_story(df, _why())
    slides = sv.build_slides(df, st, _why())
    ch = next(x for x in slides if x["chart"] and x["chart"]["type"] == "first_last")
    pct = ch["chart"]["pct"]
    assert _has(ch["body"], abs(pct), 1) and sv.say(f"{abs(pct):.1f}", True) in ch["speech"]
    wy = next(x for x in slides if "لو سألنا ليه" in x["body"])
    assert _has(wy["body"], 1234.5, 2) and sv.say("1234.50") in wy["speech"]
    first = slides[[x["kind"] for x in slides].index("point")]
    assert "فيها" in first["body"] or first["kind"] == "point"
    assert all("{" not in x["speech"] and "}" not in x["speech"] for x in slides)


def test_long_slide_text_is_never_cut_off():
    s_ = {"kind": "point", "title": "t", "chart": {"type": "stat", "big": "9"},
          "body": "كلمة " * 28, "meaning": "معنى " * 20, "next": "خطوة " * 20}
    img = sv.render_slide(s_, 0, 3)
    assert img.size == (sv.W, sv.H)
    # bottom strip (under the dots row) must be background only: text never runs off the slide
    strip = img.crop((0, sv.H - 30, sv.W, sv.H)).convert("L")
    assert strip.getextrema()[1] - strip.getextrema()[0] < 40
