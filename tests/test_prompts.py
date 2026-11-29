def test_chat_prompt_exists():
    from app.llm.prompts import CHAT_SYSTEM_PROMPT
    assert isinstance(CHAT_SYSTEM_PROMPT, str)
    assert len(CHAT_SYSTEM_PROMPT) > 100


def test_chat_prompt_mentions_dialect():
    from app.llm.prompts import CHAT_SYSTEM_PROMPT
    assert "عامية" in CHAT_SYSTEM_PROMPT or "dialect" in CHAT_SYSTEM_PROMPT.lower()


def test_chat_prompt_mentions_business_scope():
    from app.llm.prompts import CHAT_SYSTEM_PROMPT
    assert "بيانات" in CHAT_SYSTEM_PROMPT


def test_chat_prompt_contains_no_fake_numbers():
    import re
    from app.llm.prompts import CHAT_SYSTEM_PROMPT
    # must not contain specific numeric examples
    assert not re.search(r"\b\d{3,}\b", CHAT_SYSTEM_PROMPT)
