"""Gemini behind the LLMClient interface. The SDK is imported lazily so the app starts without it or without a key."""
from __future__ import annotations

from app.llm.base import LLMClient, LLMError, LLMResult, NullClient


class GeminiClient:
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: int = 30):
        self._api_key, self.model, self._timeout = api_key, model, timeout_s

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def generate(self, prompt: str, max_output_tokens: int = 800, system_instruction: str | None = None) -> LLMResult:
        try:
            import google.generativeai as genai

            genai.configure(api_key=self._api_key)
            kwargs = {"system_instruction": system_instruction} if system_instruction else {}
            model = genai.GenerativeModel(
                model_name=self.model,
                generation_config={"temperature": 0.2, "max_output_tokens": max_output_tokens}, **kwargs)
            resp = model.generate_content(prompt, request_options={"timeout": self._timeout})
            text = resp.text
        except Exception as e:  # SDK/network/quota/safety block: never leak the key or a stack trace to the UI
            raise LLMError(f"Gemini request failed ({type(e).__name__}).") from None
        if not text or not text.strip():
            raise LLMError("Gemini returned an empty answer.")
        return LLMResult(text.strip(), self.model)


def get_client(settings=None) -> LLMClient:
    """Gemini when a key is configured, otherwise a client that reports 'not available'."""
    if settings is None:
        from helper.config import get_settings

        settings = get_settings()
    if settings.GOOGLE_API_KEY:
        return GeminiClient(settings.GOOGLE_API_KEY, settings.GEMINI_MODEL)
    return NullClient()
