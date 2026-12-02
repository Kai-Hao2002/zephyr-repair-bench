"""core/llm_usage.is_truncated：各供應商的截斷結束原因 (2026-11-16)。"""
from types import SimpleNamespace

from core.llm_usage import extract_usage, is_truncated


def _msg(meta, usage=None):
    return SimpleNamespace(response_metadata=meta, usage_metadata=usage)


def test_truncation_reasons_per_provider():
    assert is_truncated(_msg({"finish_reason": "length"}))           # OpenAI-compatible (Qwen proxy)
    assert is_truncated(_msg({"stop_reason": "max_tokens"}))         # Anthropic
    assert is_truncated(_msg({"finish_reason": "MAX_TOKENS"}))       # Gemini
    assert is_truncated(_msg({"finish_reason": SimpleNamespace(name="MAX_TOKENS")}))  # Gemini enum


def test_normal_stops_and_missing_metadata():
    for meta in ({"finish_reason": "stop"}, {"finish_reason": "tool_calls"}, {"stop_reason": "end_turn"},
                 {"finish_reason": "STOP"}, {}, None):
        assert not is_truncated(_msg(meta))
    assert not is_truncated(object())


def test_extract_usage_carries_flag():
    e = extract_usage(_msg({"finish_reason": "length"}, {"input_tokens": 3, "output_tokens": 8192}), "n", "m")
    assert e == {"node": "n", "model": "m", "input_tokens": 3, "output_tokens": 8192, "truncated": True}


def test_parsed_output_returns_the_parsed_object():
    from core.llm_usage import parsed_output
    obj = object()
    assert parsed_output({"raw": None, "parsed": obj, "parsing_error": None}, "x") is obj


def test_parsed_output_failure_is_a_clear_error_counted_as_other():
    import pytest
    import evaluate
    from core.llm_usage import StructuredOutputError, parsed_output
    with pytest.raises(StructuredOutputError, match=r"\[analyzer\].*could not be parsed \(ValueError\)") as info:
        parsed_output({"raw": None, "parsed": None, "parsing_error": ValueError("503 timeout in model text")}, "analyzer")
    # 和以前的 AttributeError 一樣記成 error_kind="other"：模型輸出的內容不會讓它被當成暫時性錯誤。
    # Counted as error_kind "other", like the old AttributeError: model text cannot make it look transient.
    assert evaluate._error_kind(info.value) == "other"
    assert evaluate._error_kind(AttributeError("'NoneType' object has no attribute 'reasoning'")) == "other"


def test_analyzer_node_raises_structured_output_error(monkeypatch):
    import pytest
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    import agents.analyzer as analyzer
    from core.llm_usage import StructuredOutputError

    class FakeLLM:
        def with_structured_output(self, schema, include_raw):
            return RunnableLambda(lambda _: {"raw": AIMessage(content=""), "parsed": None, "parsing_error": ValueError()})

    monkeypatch.setattr(analyzer, "get_chat_model", lambda **_: FakeLLM())
    with pytest.raises(StructuredOutputError):
        analyzer.analyzer_node({"iterations": 0, "current_error_log": "error: x", "pending_token_usage": []})
