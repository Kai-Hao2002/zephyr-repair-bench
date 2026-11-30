"""Quota/budget errors stop the batch instead of being retried as transient (core/llm_retry.py).
Run: python tests/test_llm_retry_quota.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.llm_retry import call_with_retry, is_daily_quota, is_transient  # noqa: E402

SPEND_CAP = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Your project has exceeded its monthly "
             "spending cap. Please go to AI Studio at https://ai.studio/spend to manage your project spend cap.', "
             "'status': 'RESOURCE_EXHAUSTED'}}")


def test_spending_cap_is_quota_not_transient():
    e = RuntimeError(SPEND_CAP)
    assert is_daily_quota(e) and not is_transient(e)


def test_wrapped_spending_cap_detected():
    try:
        try:
            raise RuntimeError(SPEND_CAP)
        except RuntimeError as inner:
            raise ValueError("langchain wrapper") from inner
    except ValueError as outer:
        assert is_daily_quota(outer) and not is_transient(outer)


def test_plain_rate_limit_still_transient():
    e = RuntimeError("429 RESOURCE_EXHAUSTED: Resource has been exhausted (e.g. check quota).")
    assert is_transient(e) and not is_daily_quota(e)


def test_spending_cap_raises_without_retry():
    calls = []

    def fn():
        calls.append(1)
        raise RuntimeError(SPEND_CAP)
    try:
        call_with_retry(fn, what="test")
    except RuntimeError:
        pass
    assert calls == [1]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
