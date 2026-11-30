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
