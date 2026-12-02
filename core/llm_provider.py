# core/llm_provider.py
"""
跨模型比較需要同一套 pipeline 換不同 LLM 供應商跑——這支模組把「用
哪個供應商/模型」這個決定，從散落在 agents/*.py 各處寫死的
`ChatGoogleGenerativeAI(model="gemini-2.5-...")` 集中成一個工廠函式。

「供應商」是整次 evaluate.py 執行期間的單一設定 (跟 board/target_app 這種
逐案例才會變的東西不同)，所以刻意不透過 LangGraph 的 state 傳遞，而是像
agents/patch_expert.py 的 MAX_PATCH_CONTEXT_CHARS 一樣是模組層級的設定——
evaluate.py 在整個行程一開始呼叫一次 set_provider()，之後 agents/*.py 每次
呼叫 get_chat_model() 都讀到同一個值，不用把 provider 字串一路往下傳過
Analyzer/Knowledge/Patch/Supervisor 每一層函式簽名。

RTOS repair role 分兩種 (各供應商的「便宜/快速」vs「強力/複雜任務」模型；
論文的實驗都用 --single-model，兩個角色是同一個模型)：
- "fast": 分類/壓縮這種輕量任務 (Analyzer 的錯誤分類、Supervisor 的
  Context Compression)。
- "pro": 修補生成這種需要看大量上下文、產生結構化 diff 的任務 (Patch
  Expert、B1/B2/B3 baseline 的修補生成)。

Embedding 模型 (rag/hybrid_retriever.py 的 Hybrid RAG 語意層) 刻意
不透過這裡切換：跨供應商比較時語意
檢索層維持用 Gemini 的 embedding 模型，只有生成式 LLM 呼叫 (分類/修補/
壓縮) 隨 provider 切換——這是跨模型比較真正
要測的東西，不是檢索層本身。

The cross-model comparison needs the same pipeline runnable against
different LLM providers — this module centralizes the "which
provider/model" decision, previously hardcoded as
`ChatGoogleGenerativeAI(model="gemini-2.5-...")` scattered across
agents/*.py, into one factory function.

"Provider" is a single setting for the whole evaluate.py run (unlike
board/target_app, which vary per case), so it's deliberately not threaded
through LangGraph state — instead it's a module-level setting, the same
pattern as agents/patch_expert.py's MAX_PATCH_CONTEXT_CHARS: evaluate.py
calls set_provider() once at process start, and every agents/*.py call to
get_chat_model() afterward reads that same value, without threading a
provider string down through every Analyzer/Knowledge/Patch/Supervisor
function signature.

Two roles cover the RTOS repair pipeline's LLM calls (each provider's
cheap/fast vs. strong model; the thesis runs use --single-model, so both roles share one model):
- "fast": lightweight classification/compression (Analyzer's error
  categorization, Supervisor's Context Compression).
- "pro": patch generation — large context, structured diff output (Patch
  Expert, and the B1/B2/B3 baselines' patch generation).

The embedding model (rag/hybrid_retriever.py's Hybrid RAG semantic
layer) is deliberately NOT switched here: the semantic retrieval layer stays on Gemini's embedding
model across providers — only the generative LLM calls (classification/
patching/compression) switch with the provider. That's what the cross-model comparison
actually measures, not the retrieval layer itself.
"""
import functools
import os
from typing import Any, Optional, Tuple

_DEFAULT_PROVIDER = "gemini"

# 每個供應商在 "fast"/"pro" 這兩個角色各自對應的實際模型名稱。Gemini 沿用
# 既有程式碼原本就在用的兩個模型。2026-11-28 移除沒有用到的 anthropic、openai 供應商
# (論文只用 Gemini 和 Qwen3；舊程式在 tag results-2026-11)。
# The concrete model name each provider maps to for the "fast"/"pro" roles.
# Gemini reuses the two models the existing code already used. The unused anthropic and openai
# providers were removed 2026-11-28 (the thesis uses Gemini and Qwen3; old code at tag results-2026-11).
_MODEL_BY_PROVIDER_AND_ROLE = {
    # 預設 gemini-4-argon (2026-11-16 起；之前預設 gemini-3.8-flash，但 Gemini 4 主實驗與 2.5 Flash 重跑都用
    # ZEPHYR_GEMINI_MODEL 指定，實際模型記在 run_meta.models)。寫死確切 ID，不用會自動改指向的別名。
    # Default gemini-4-argon (from 2026-11-16; previously gemini-3.8-flash, but the Gemini 4 main run and the
    # 2.5 Flash rerun both set ZEPHYR_GEMINI_MODEL; the model used is in run_meta.models). Exact IDs, no aliases.
    "gemini": {"fast": "gemini-4-argon", "pro": "gemini-4-argon"},
    # 2026-11-08 跨模型實驗：Qwen3 走 OpenAI 相容端點 (ZEPHYR_QWEN_BASE_URL)，搭配 --single-model。
    # 2026-11-08 cross-model runs: Qwen3 through an OpenAI-compatible endpoint (ZEPHYR_QWEN_BASE_URL), with
    # --single-model.
    "qwen": {"fast": "qwen.qwen3-235b-a22b-2507", "pro": "qwen.qwen3-235b-a22b-2507"},
}

# 各供應商的金鑰環境變數，依序找第一個有值的。
# API-key environment variables per provider, first non-empty wins.
_API_KEY_ENVS = {"gemini": ("GEMINI_API_KEY",), "qwen": ("QWEN_API_KEY",)}


def qwen_base_url() -> str:
    """Qwen3 的 OpenAI 相容端點，必須用 ZEPHYR_QWEN_BASE_URL 指定 (沒有預設值)。每次呼叫時才讀環境變數。
    Qwen3's OpenAI-compatible endpoint; must be set via ZEPHYR_QWEN_BASE_URL (no default). Read on every call."""
    url = os.environ.get("ZEPHYR_QWEN_BASE_URL", "").strip()
    if not url:
        raise RuntimeError("provider 'qwen' needs ZEPHYR_QWEN_BASE_URL (an OpenAI-compatible endpoint)")
    return url


# Qwen 的單次輸出上限：未設定時不送 max_tokens (用代理/模型預設，實測 8,192)。
# Qwen's per-call output cap: no max_tokens unless set (proxy/model default, measured 8,192).
QWEN_MAX_TOKENS = int(os.environ["ZEPHYR_QWEN_MAX_TOKENS"]) if os.environ.get("ZEPHYR_QWEN_MAX_TOKENS") else None


_provider = os.environ.get("ZEPHYR_LLM_PROVIDER", _DEFAULT_PROVIDER)

# 單模型模式：開啟後 "fast" 角色也改用該供應商的 "pro" 模型，整條 pipeline 只用一個
# 模型。跨供應商比較時，「哪個模型算另一家的 fast 等價物」是主觀對應，會變成
# 額外的混淆變因；單模型模式讓「換供應商」只改變一個東西。論文的實驗都開啟 (--single-model)。
# Single-model mode: when on, the "fast" role also uses the provider's "pro" model, so
# the whole pipeline runs on one model. In a cross-provider comparison, "which model
# is the other provider's fast equivalent" is a subjective mapping and becomes an extra
# confound; single-model mode makes "switching provider" change exactly one thing.
# Every thesis run has it on (--single-model).
_single_model = os.environ.get("ZEPHYR_SINGLE_MODEL", "").strip().lower() in ("1", "true", "yes")


def get_api_key(provider: Optional[str] = None) -> str:
    """回傳目前 (或指定) 供應商的金鑰，找不到時回傳空字串。不印出金鑰。
    Returns the key for the current (or given) provider, or "" if none is set. Never printed."""
    for name in _API_KEY_ENVS.get(provider or _provider, ()):
        if os.environ.get(name):
            return os.environ[name]
    return ""


def api_key_env_names(provider: Optional[str] = None) -> Tuple[str, ...]:
    return _API_KEY_ENVS.get(provider or _provider, ())


def set_provider(provider: str) -> None:
    """整次 evaluate.py 執行期間呼叫一次 (main() 裡，剖析完 --model-provider
    之後)，之後所有 get_chat_model() 呼叫都讀到這個值。"""
    if provider not in _MODEL_BY_PROVIDER_AND_ROLE:
        raise ValueError(f"unknown provider '{provider}', expected one of {sorted(_MODEL_BY_PROVIDER_AND_ROLE)}")
    global _provider
    _provider = provider


def get_provider() -> str:
    return _provider


def set_single_model(enabled: bool) -> None:
    """跟 set_provider 一樣，整次執行開頭呼叫一次 (Call once at process start, like set_provider)."""
    global _single_model
    _single_model = bool(enabled)


def is_single_model() -> bool:
    return _single_model


# 環境變數 ZEPHYR_GEMINI_MODEL 有設定時，gemini 的 fast/pro 兩個角色都改用這個模型
# (2.5 Flash 與 Gemini 4 的評測都用它指定：gemini-2.5-flash、gemini-4-argon)。實際用的
# 模型經 get_model_name() 記進 run_meta.models。未設定時維持上面的對照表。
# When ZEPHYR_GEMINI_MODEL is set, both gemini roles use that model (the 2.5 Flash and
# Gemini 4 runs both set it: gemini-2.5-flash, gemini-4-argon). The model actually used is
# recorded in run_meta.models via get_model_name(). Unset keeps the table above.
_gemini_model_override = os.environ.get("ZEPHYR_GEMINI_MODEL", "").strip()


def _model_for_role(role: str) -> str:
    if role not in ("fast", "pro"):
        raise ValueError(f"unknown role '{role}', expected 'fast' or 'pro'")
    if _provider == "gemini" and _gemini_model_override:
        return _gemini_model_override
    models = _MODEL_BY_PROVIDER_AND_ROLE[_provider]
    return models["pro"] if _single_model else models[role]


def get_model_name(role: str) -> str:
    """呼叫端 (agents/*.py) 記 token 用量時要標記用的實際模型名稱字串——
    不能寫死 "gemini-2.5-pro" 之類的固定字串，跨供應商比較時會失真。"""
    return _model_for_role(role)


# 修補生成呼叫的逾時秒數，所有 pipeline 共用。300 秒對 gemini-4-argon 太短：SDK 會把這個值放進
# X-Server-Timeout，伺服器到期就回 504，重試也沒用 (2026-10-31 實測，同一筆 900 秒內一次成功)。
# Timeout for patch-generation calls, shared by all pipelines. 300s is too short for gemini-4-argon:
# the SDK sends this value as X-Server-Timeout and the server answers 504 once it expires, so retries
# cannot help (measured 2026-10-31: the same case succeeded first try with 900s).
PATCH_LLM_TIMEOUT = 900


@functools.lru_cache(maxsize=None)
def _qwen_chat_class() -> type:
    """Qwen 用的 ChatOpenAI 子類別：OpenAI 相容端點，結構化輸出用 function calling。只在第一次用到時
    import langchain_openai 並定義一次 (只用 Gemini 時不需要這個套件)。
    ChatOpenAI subclass for Qwen: an OpenAI-compatible endpoint whose structured output uses function calling.
    langchain_openai is imported and the class defined once, on first use (Gemini-only runs never need it)."""
    from langchain_openai import ChatOpenAI

    class _ChatQwen(ChatOpenAI):
        def with_structured_output(self, schema, **kwargs):
            kwargs.setdefault("method", "function_calling")
            return super().with_structured_output(schema, **kwargs)

    return _ChatQwen


def get_chat_model(role: str, temperature: float = 0, timeout: int = 120) -> Any:
    """
    role 必須是 "fast" 或 "pro"。回傳的物件都是 LangChain 的
    BaseChatModel，介面 (invoke/with_structured_output(include_raw=True)/
    回傳值的 usage_metadata) 在兩個供應商之間一致，呼叫端 (agents/*.py) 不
    需要因為換供應商而改寫呼叫方式。

    role must be "fast" or "pro". All returned objects are LangChain
    BaseChatModel instances — the interface (invoke/
    with_structured_output(include_raw=True)/the response's
    usage_metadata) is consistent across both providers, so callers
    (agents/*.py) never need to change how they call this just because the
    provider changed.
    """
    model = _model_for_role(role)

    # SDK 自己的重試關掉 (Gemini 的 attempts=1 即只呼叫一次)：重試一律交給
    # core/llm_retry.py，否則 SDK 對逾時的 6 次快速重試會讓一個卡住的請求
    # 在外層還沒判定卡住前就先耗掉 6 × timeout。
    # SDK-level retries disabled (Gemini attempts=1 means a single call):
    # retries are left entirely to core/llm_retry.py, otherwise the SDK's 6
    # quick retries on timeouts burn 6 x timeout on a hung request before the
    # outer layer can even detect the hang.
    if _provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, timeout=timeout, max_retries=1)
    if _provider == "qwen":
        extra = {"max_tokens": QWEN_MAX_TOKENS} if QWEN_MAX_TOKENS else {}
        return _qwen_chat_class()(model=model, temperature=temperature, timeout=timeout, max_retries=0,
                         base_url=qwen_base_url(), api_key=get_api_key(), **extra)
    raise ValueError(f"unknown provider '{_provider}'")  # pragma: no cover - set_provider already validates
