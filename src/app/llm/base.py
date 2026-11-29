"""LLM interface. The app talks to this, never to a vendor SDK directly, so the provider can be swapped or faked."""
from dataclasses import dataclass
from typing import Optional, Protocol


class LLMError(Exception):
    """Any LLM failure (no key, quota, timeout, bad reply). Callers fall back to deterministic output."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str = ""


class LLMClient(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def generate(self, prompt: str, max_output_tokens: int = 800, system_instruction: Optional[str] = None) -> LLMResult: ...


class NullClient:
    """Used when no API key is configured: the app keeps working with deterministic text only."""
    name = "none"
    available = False

    def generate(self, prompt: str, max_output_tokens: int = 800, system_instruction: Optional[str] = None) -> LLMResult:
        raise LLMError("No LLM is configured (GOOGLE_API_KEY is not set).")


class FakeClient:
    """Test double. `reply` is a string or a callable(prompt) -> string. Records the prompts it received."""
    name = "fake"
    available = True

    def __init__(self, reply="", error: Optional[Exception] = None):
        self.reply, self.error, self.prompts = reply, error, []

    def generate(self, prompt: str, max_output_tokens: int = 800, system_instruction: Optional[str] = None) -> LLMResult:
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return LLMResult(self.reply(prompt) if callable(self.reply) else self.reply, "fake")
