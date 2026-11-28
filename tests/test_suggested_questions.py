import pandas as pd
import pytest

from helper.suggested_questions import suggest_questions


def _df():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]),
        "sales": [10.0, 20.0, 30.0, 40.0],
        "region": ["N", "S", "N", "S"],
    })


def test_empty_df_returns_empty_list():
    assert suggest_questions(pd.DataFrame()) == []
    assert suggest_questions(None) == []


def test_template_mode_returns_list_for_numeric_and_categorical():
    out = suggest_questions(_df())
    assert out == ["ما هو إجمالي sales؟", "ما هو متوسط sales حسب region؟", "كيف تغير sales عبر date؟"]


def test_template_caps_at_n_and_five():
    wide = pd.DataFrame({f"n{i}": [1.0, 2.0] for i in range(6)})
    assert len(suggest_questions(wide)) == 5
    assert len(suggest_questions(wide, n=2)) == 2
    assert len(suggest_questions(wide, n=99)) == 5


def test_no_numeric_columns_returns_empty_list():
    assert suggest_questions(pd.DataFrame({"a": ["x", "y"]})) == []


def test_llm_success_is_used_and_gets_columns_only():
    seen = []

    def llm(p):
        seen.append(p)
        return "- ما هي أعلى منطقة مبيعاً؟\nكم عدد الصفوف؟\n\n"

    out = suggest_questions(_df(), llm_client=llm)
    assert out == ["ما هي أعلى منطقة مبيعاً؟", "كم عدد الصفوف؟"]
    assert "sales" in seen[0] and "40.0" not in seen[0] and "2024" not in seen[0]


def test_llm_exception_falls_back_to_template():
    def boom(p):
        raise RuntimeError("quota")

    assert suggest_questions(_df(), llm_client=boom) == suggest_questions(_df())


@pytest.mark.parametrize("reply", ["", "   ", None, 5, "no questions here", "blah\nblah"])
def test_llm_returns_broken_format_falls_back(reply):
    assert suggest_questions(_df(), llm_client=lambda p: reply) == suggest_questions(_df())


def test_no_mutation_of_input_df():
    df = _df()
    original = df.copy()
    suggest_questions(df)
    suggest_questions(df, llm_client=lambda p: "سؤال؟")
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("bad", [5, "text", [1, 2], pd.DataFrame({"a": [None, None]})])
def test_never_raises_on_weird_input(bad):
    assert isinstance(suggest_questions(bad), list)


def test_no_domain_specific_terms():
    """Guard against domain-specific hardcoding (churn, revenue, sales, etc.)."""
    import inspect
    from helper import suggested_questions as sq_module
    src = inspect.getsource(sq_module).lower()
    forbidden = [
        "churn", "revenue", "sales", "profit", "customer", "product",
        "employee", "attrition", "revenue", "subscription",
    ]
    for term in forbidden:
        assert term not in src, f"Domain-specific term found: {term}"


def test_works_on_any_schema():
    """Same function must work on unrelated schemas."""
    df1 = pd.DataFrame({
        "temperature": [10, 20, 30],
        "humidity": [50, 60, 70],
        "city": ["A", "B", "A"],
    })
    df2 = pd.DataFrame({
        "stock_price": [100, 101, 99],
        "volume": [1000, 2000, 1500],
        "ticker": ["AAPL", "GOOGL", "AAPL"],
    })
    assert isinstance(suggest_questions(df1), list)
    assert isinstance(suggest_questions(df2), list)


def test_zero_one_flags_and_ids_are_not_the_first_question():
    df = pd.DataFrame({"flag": [0, 1] * 10, "id": range(20), "amount": [float(i % 7) + 1.5 for i in range(20)], "g": list("ab") * 10})
    assert suggest_questions(df, n=1)[0] == "ما هو إجمالي amount؟"
    only_flag = pd.DataFrame({"flag": [0, 1] * 10})
    assert suggest_questions(only_flag, n=1)  # still answers when a flag is all there is
