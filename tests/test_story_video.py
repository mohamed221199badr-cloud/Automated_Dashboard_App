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
    assert slides[0]["kind"] == "title" and slides[-1]["kind"] == "closing" and len(slides) == 5
    charts = [s["chart"]["type"] for s in slides if s["chart"]]
    assert charts == ["donut", "first_last", "bars"]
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
    assert r["ok"] is True and r["slides"] == 5 and r["bytes"][4:8] == b"ftyp"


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
