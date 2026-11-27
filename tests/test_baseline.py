"""Baseline smoke tests: the existing dashboard must start and render without any API key."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).resolve().parent.parent / "src"
VIEWS = ["📋Basic Information And summary Statistics", "📊General EDA", "🎮Interactive Dashboard", "🤖Automated EDA Report", "💡Proactive Insights", "💬Chat with your data"]


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def test_settings_work_without_key():
    from helper.config import Settings

    s = Settings(_env_file=None)
    assert s.GOOGLE_API_KEY is None
    assert "csv" in s.FILE_ALLOWED_TYPES


def test_generate_text_without_key_gives_clear_error():
    from models import generate_text

    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        generate_text(None, "x")


@pytest.fixture(scope="module")
def app():
    """Start the app once (the first run is slow) and reuse it for every view."""
    import os

    os.environ.pop("GOOGLE_API_KEY", None)
    old = os.getcwd()
    os.chdir(SRC)
    try:
        yield AppTest.from_file(str(SRC / "streamlit.py"), default_timeout=180).run()
    finally:
        os.chdir(old)


def test_default_view_renders_without_exception(app):
    assert not app.exception, [e.value for e in app.exception]


@pytest.mark.parametrize("view", VIEWS[1:])
def test_other_views_render_without_exception(app, view):
    app.radio[0].set_value(view).run()
    assert not app.exception, [e.value for e in app.exception]
