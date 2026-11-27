from unittest import mock

import pytest

from helper.config import Settings, get_settings


def test_default_model_is_not_the_retired_one():
    assert Settings(_env_file=None).GEMINI_MODEL == "gemini-3.5-flash-lite"


def test_model_name_comes_from_settings(monkeypatch):
    import models.gemini_model as gm

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_MODEL", "my-model")
    get_settings.cache_clear()
    try:
        with mock.patch.object(gm.genai, "configure") as conf, mock.patch.object(gm.genai, "GenerativeModel") as gen:
            gen.return_value.generate_content.return_value.text = "ok"
            assert gm.generate_text("img", "prompt") == "ok"
            conf.assert_called_once_with(api_key="test-key-not-real")
            assert gen.call_args.kwargs["model_name"] == "my-model"
    finally:
        get_settings.cache_clear()
