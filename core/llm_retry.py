"""
LLM/embedding API 暫時性錯誤 (503/429/逾時/斷線) 的退避重試。

供應商 SDK 自己也會重試 (google-genai 預設約 1/2/4/8/16 秒的短間隔)，但
503 過載常常持續好幾分鐘，短重試用完就讓整個案例變成 error (上次 80 次
執行有 4 次，例如 "The read operation timed out")。這裡在 SDK 之外再包一層
長間隔退避 (30s 起跳，最多 5 次重試、約 15 分鐘)，只重試暫時性錯誤；4xx
參數錯誤、結構化輸出解析失敗這類確定性錯誤照樣直接拋出。

每次重試、以及「悄悄退回」的降級 (embedding 失敗退回純 BM25、Supervisor
壓縮失敗退回截斷) 都記成事件，evaluate.py 逐案例寫進 results.json 的
api_events，讓暫時性錯誤對結果的影響看得到，而不是默默混進數字裡。

Backoff retry for transient LLM/embedding API errors (503/429/timeouts/
disconnects).

Provider SDKs retry on their own (google-genai defaults to short ~1/2/4/8/16s
waits), but 503 overloads often last minutes; once those short retries run
out the whole case becomes an error (4 out of 80 runs last time, e.g. "The
read operation timed out"). This adds a long-interval backoff layer on top
(starting at 30s, up to 5 retries, ~15 minutes), retrying only transient
errors; deterministic errors (4xx bad requests, structured-output parse
failures) still raise immediately.

Each retry, and each silent degradation (embedding failure falling back to
plain BM25, Supervisor compression failure falling back to truncation), is
recorded as an event; evaluate.py writes them per case into results.json's
api_events, so transient errors' effect on results is visible instead of
silently mixed into the numbers.
"""
import logging
import os
import random
import re
import time
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)

# FREE_TIER=1 (免費層金鑰)：503 也算進每日額度 (例如 gemini-3.8-flash 免費層每專案每天 20 次)，
# 改成只重試 2 次、間隔拉長，避免一次 503 就耗掉好幾次額度。付費金鑰不設這個變數，行為不變。
# FREE_TIER=1 (free-tier keys): 503s count toward the daily quota (e.g. 20/day/project for
# gemini-3.8-flash), so retry only twice with longer waits. Unset for paid keys (unchanged).
FREE_TIER = os.environ.get("FREE_TIER") == "1"
_BACKOFF_SECONDS = (120, 600) if FREE_TIER else (30, 60, 120, 240, 480)
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
_TRANSIENT_MESSAGE_RE = re.compile(
    r"\b(408|429|500|502|503|504|529)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|DEADLINE_EXCEEDED|overloaded|"
    r"timed out|timeout|Server disconnected|Connection reset|Connection aborted|Connection refused",
    re.IGNORECASE,
)

_events: List[Dict[str, Any]] = []

# 評測模式 (evaluate.py 開啟) 下，Hybrid RAG 語意重排失敗不准悄悄退回純
# BM25，改成拋出 RetrievalDegradedError，讓該案例記成 error、之後單筆重跑
# ——確保 Proposed 的每一筆結果都真的用了 Hybrid 檢索。
# In evaluation mode (enabled by evaluate.py), a Hybrid RAG semantic
# re-rank failure may not silently fall back to plain BM25; it raises
# RetrievalDegradedError instead, so the case is recorded as an error and
# rerun alone — ensuring every Proposed result really used Hybrid retrieval.
_strict_fallbacks = False


class RetrievalDegradedError(RuntimeError):
    pass


def set_strict_fallbacks(enabled: bool) -> None:
    global _strict_fallbacks
    _strict_fallbacks = bool(enabled)


def strict_fallbacks() -> bool:
    return _strict_fallbacks


def _transient_exception_types() -> tuple:
    types = [TimeoutError, ConnectionError]
    try:
        import httpx
        types += [httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError]
    except ImportError:  # pragma: no cover
        pass
    for module_name in ("openai",):
        try:
            module = __import__(module_name)
            types.append(module.APIConnectionError)  # APITimeoutError is a subclass
        except (ImportError, AttributeError):  # pragma: no cover
            pass
    return tuple(types)


_TRANSIENT_TYPES = _transient_exception_types()


# 每日配額用完 (例如 embedding 免費層級的 EmbedContentRequestsPerDay...
# PerModel-FreeTier，2026-09-26 實測) 雖然也是 429，但要到隔天才恢復，
# 退避 15 分鐘沒有意義，直接視為非暫時性錯誤。
# An exhausted daily quota (e.g. the embedding free tier's
# EmbedContentRequestsPerDay...PerModel-FreeTier, observed 2026-09-26) is
# also a 429 but only resets the next day; a 15-minute backoff is pointless,
# so it counts as non-transient.
# 2026-11-08：預付額度或預算用完也同樣處理：停下整批、不算成結果。"Budget has been exceeded" 與
# "insufficient_quota" 來自 LiteLLM 代理與 OpenAI 相容端點 (Qwen)；"credit balance is too low" 是已移除的
# Anthropic 供應商的訊息，保留是因為 LiteLLM 代理後面接的上游也可能回這個訊息。
# 2026-11-08: an exhausted prepaid credit or budget is handled the same way: stop the batch, never count it as a
# result. "Budget has been exceeded" and "insufficient_quota" come from the LiteLLM proxy and OpenAI-compatible
# endpoints (Qwen); "credit balance is too low" is the removed Anthropic provider's message, kept because an
# upstream behind a LiteLLM proxy may still return it.
# 2026-11-16：Gemini 的月支出上限 (429 RESOURCE_EXHAUSTED "...exceeded its monthly spending cap") 也一樣；之前被當成
# 暫時性錯誤，每個呼叫白白退避約 15 分鐘，整批也不會停。
# 2026-11-16: Gemini's monthly spending cap (429 RESOURCE_EXHAUSTED "...exceeded its monthly spending cap") too; it was
# treated as transient, so every call backed off ~15 minutes for nothing and the batch never stopped.
_DAILY_QUOTA_RE = re.compile(r"PerDay|credit balance is too low|Budget has been exceeded|insufficient_quota|"
                             r"spending cap", re.IGNORECASE)


def is_daily_quota(exc: BaseException) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if _DAILY_QUOTA_RE.search(str(exc)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def is_transient(exc: BaseException) -> bool:
    """沿著 __cause__/__context__ 往下找：LangChain 常把 SDK 例外再包一層。
    Walks __cause__/__context__, since LangChain often re-wraps SDK exceptions."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if _DAILY_QUOTA_RE.search(str(exc)):
            return False
        if isinstance(exc, _TRANSIENT_TYPES):
            return True
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if isinstance(code, int) and code in _TRANSIENT_HTTP_CODES:
            return True
        if _TRANSIENT_MESSAGE_RE.search(str(exc)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


# 同一個呼叫逾時幾次就判定為「卡住」而放棄 (見 LLMHangError)。
# How many timeouts of the same call count as a hang and give up (see LLMHangError).
_MAX_TIMEOUT_ATTEMPTS = 3


class LLMHangError(RuntimeError):
    """
    同一個呼叫連續逾時 _MAX_TIMEOUT_ATTEMPTS 次。2026-09-27 實測：少數請求
    (約 2% 的案例) 會讓 Gemini 2.5 Pro 進入極長的思考，有時 2 分鐘內回應、
    有時超過 25 分鐘都沒有任何輸出 (串流也收不到第一個 chunk)；同一時間其他
    請求正常，所以不是 API 故障或額度問題，一直重試只會一筆耗掉好幾小時。
    evaluate.py 把它記成 error_kind="llm_hang"，之後換時段再單筆重跑。

    The same call timed out _MAX_TIMEOUT_ATTEMPTS times. Observed 2026-09-27:
    a few requests (~2% of cases) send Gemini 2.5 Pro into extremely long
    thinking — sometimes answering within 2 minutes, sometimes producing no
    output for over 25 minutes (not even a first streamed chunk) — while other
    requests succeed at the same time, so it is neither an outage nor a quota
    issue, and retrying indefinitely burns hours per case. evaluate.py records
    it as error_kind="llm_hang" for a later rerun at a different time.
    """


def _is_timeout(exc: BaseException) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, TimeoutError) or type(exc).__name__ in ("ReadTimeout", "WriteTimeout", "PoolTimeout", "APITimeoutError"):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def call_with_retry(fn: Callable[[], Any], *, what: str) -> Any:
    """呼叫 fn()；遇到暫時性錯誤就退避重試，用完次數或非暫時性錯誤則原樣拋出；
    同一個呼叫逾時 _MAX_TIMEOUT_ATTEMPTS 次則拋出 LLMHangError。
    Calls fn(); backs off and retries on transient errors, re-raising as-is
    once retries run out or on a non-transient error; raises LLMHangError
    once the same call has timed out _MAX_TIMEOUT_ATTEMPTS times."""
    timeouts = 0
    for attempt in range(len(_BACKOFF_SECONDS) + 1):
        try:
            return fn()
        except Exception as e:
            if _is_timeout(e):
                timeouts += 1
                if timeouts >= _MAX_TIMEOUT_ATTEMPTS:
                    _events.append({"kind": "hang", "what": what, "timeouts": timeouts, "error": _describe(e)})
                    raise LLMHangError(f"[{what}] timed out {timeouts} times in a row; giving up: {_describe(e)}") from e
            if attempt == len(_BACKOFF_SECONDS) or not is_transient(e):
                raise
            wait = _BACKOFF_SECONDS[attempt] * random.uniform(0.8, 1.2)
            logger.warning(f"[{what}] Transient API error ({_describe(e)}); retry {attempt + 1}/{len(_BACKOFF_SECONDS)} in {wait:.0f}s")
            _events.append({"kind": "retry", "what": what, "attempt": attempt + 1,
                            "error": _describe(e), "wait_seconds": round(wait)})
            time.sleep(wait)


def record_fallback(what: str, exc: BaseException) -> None:
    """記下一次「失敗後悄悄退回」的降級。Records a silent fall-back-on-failure degradation."""
    logger.warning(f"[{what}] Falling back after error: {_describe(exc)}")
    _events.append({"kind": "fallback", "what": what, "error": _describe(exc), "transient": is_transient(exc)})


def pop_events() -> List[Dict[str, Any]]:
    """取出並清空目前累積的事件 (evaluate.py 每個案例開始與結束時呼叫)。
    Returns and clears accumulated events (called by evaluate.py at each case's start and end)."""
    events = list(_events)
    _events.clear()
    return events
