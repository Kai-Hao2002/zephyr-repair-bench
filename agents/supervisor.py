# agents/supervisor.py
"""
Supervisor：中央調度，負責在 ApplyPatch/StaticCheck/Build 之後決定要不要
繼續重試、要退回哪一個節點，還是已經超過最大重試次數 (或已經修復成功)
該結束了；也負責 Context Compression——把每次迭代嘗試過的修補與結果記進
attempt_history，讓 Patch Expert 有跨迭代的記憶，避免在同一個已經證明
無效的方向上重複打轉。

Supervisor: central dispatch, deciding after ApplyPatch/StaticCheck/Build
whether to keep retrying, which node to bounce back to, or whether the max
retry count has been exceeded (or the repair already succeeded) and it's
time to stop; also owns Context Compression — recording each iteration's
attempted patch and outcome into attempt_history, giving the Patch Expert
cross-iteration memory so it doesn't circle on a direction already shown
not to work.
"""
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.prompts import ChatPromptTemplate

from core.state import ZephyrAgentState
from core.llm_usage import extract_usage
from core.llm_provider import get_chat_model, get_model_name
from core.llm_retry import call_with_retry, record_fallback

# 從第幾次迭代開始，把每次嘗試的結果壓成一句話再放進 attempt_history，
# 而不是繼續帶著較完整的錯誤日誌片段——迭代次數愈往後，愈需要控制
# attempt_history 餵進 Patch prompt 的成長速度，但仍然要讓 Patch 知道
# 「這個方向已經試過、沒用」。這是 write-time 的決定：只影響「從這次
# 迭代起新寫入的紀錄」，不會回頭壓縮更早、已經寫入的舊紀錄。
# From which iteration onward each attempt's outcome gets compressed to one
# sentence in attempt_history, instead of carrying a fuller log excerpt
# forward — later iterations need tighter control on how much
# attempt_history grows the Patch prompt, while still letting Patch know
# "this direction was already tried, didn't work". This is a write-time
# decision: it only affects entries newly written from this iteration on,
# never retroactively compresses older entries already written.
CONTEXT_COMPRESSION_THRESHOLD_ITERATION = 3

# 未壓縮時，每筆紀錄裡原始日誌片段最多保留的字元數——早期迭代仍然想要
# 比一句話更多的細節，但也不該無上限地把整段日誌塞進 attempt_history。
# When not compressed, the max characters of raw log excerpt kept per
# entry — early iterations still want more detail than one sentence, but
# shouldn't get an unbounded log dump into attempt_history either.
_RAW_LOG_EXCERPT_CHARS = 400


def _compress_outcome_to_one_sentence(outcome_description: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    用 role="fast" 的模型 (--single-model 時就是主模型) 把一次嘗試的內容與結果壓縮成剛好一句
    話，供 attempt_history 使用。壓縮本身失敗時 (例如 API 暫時出錯) 退回
    原始文字的前 200 字，而不是讓呼叫端節點因為這個非必要的加分步驟而
    中止——記錄一則稍微沒那麼精簡的歷史，好過完全記錄失敗讓整次迭代掛掉。

    回傳 (壓縮後文字, 這次壓縮呼叫的 token 用量或 None)——失敗時第二個值
    是 None，呼叫端不該把「壓縮失敗」也算進 token 統計。

    Compresses one attempt's content and outcome to exactly one sentence
    via the role="fast" model (the main model under --single-model), for attempt_history. Falls back
    to the first 200 chars of the raw text if the compression call itself
    fails (e.g. a transient API error) rather than letting the calling
    node abort over this non-essential step — a slightly less compact
    history entry beats failing the whole iteration over logging.

    Returns (compressed text, this compression call's token usage or None)
    — None on failure, since the caller shouldn't count a failed call
    toward the token stats.
    """
    try:
        # timeout=120 (見 agents/analyzer.py 的說明)：這裡尤其重要——沒有
        # timeout 的話，一次卡住的 API 呼叫不會被下面的 except 接住 (卡住
        # 是無限期等待，不是拋例外)，這個函式本來設計成失敗時優雅退回
        # 原始文字前 200 字，但沒有 timeout 就永遠等不到失敗發生。
        # timeout=120 (see agents/analyzer.py): especially important here —
        # without it, a hung API call is never caught by the except below
        # (hanging is indefinite blocking, not an exception); this function
        # is designed to gracefully fall back to the first 200 chars on
        # failure, but with no timeout that "failure" never arrives.
        llm = get_chat_model(role="fast", temperature=0, timeout=120)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Compress the content and outcome of the following patch attempt into exactly one sentence of English summary, "
                       "keeping the key information (which file was changed, and why it still failed). Output only this one sentence, "
                       "with no prefix, numbering, or other explanatory text."),
            ("human", "{outcome}")
        ])
        chain = prompt | llm
        response = call_with_retry(lambda: chain.invoke({"outcome": outcome_description}), what="supervisor_compression")
        usage_entry = extract_usage(response, node="supervisor_compression", model=get_model_name("fast"))
        text = str(response.text)  # gemini-3.x: content may be a list of blocks
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        return (first_line or outcome_description[:200], usage_entry)
    except Exception as e:
        record_fallback("supervisor_compression", e)
        return (outcome_description[:200], None)


def _build_iteration_log_entry(current_iter: int, *, compiled: bool, resolved: bool,
                                tool_invocation_error: bool,
                                token_usage: List[Dict[str, Any]],
                                trajectory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """兩個公開函式 (record_attempt_outcome/record_iteration_success) 共用的
    iteration_log 條目組裝邏輯，見 core/state.py 的欄位說明。"""
    return {
        "iteration": current_iter,
        "compiled": compiled,
        "resolved": resolved,
        "tool_invocation_error": tool_invocation_error,
        "token_usage": token_usage,
        "trajectory": trajectory,
    }


def record_attempt_outcome(current_iter: int, outcome_description: str, *, compiled: bool,
                            tool_invocation_error: bool, pending_token_usage: List[Dict[str, Any]],
                            trajectory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    建立這次迭代(失敗收場)要附加進 attempt_history/iteration_log 的一筆
    紀錄，回傳一個可以直接跟呼叫端節點 (apply_patch_node/static_check_node/
    devops_node/qa_node) 自己的 return dict 用 `**` 合併的 dict——不需要
    各節點自己重複判斷該不該壓縮、該怎麼組 iteration_log。

    current_iter 由呼叫端直接傳入這次迭代的編號，而不是從 state 讀取：
    apply_patch_node 自己就是遞增 iterations 的地方，呼叫當下傳進來的
    state 引數還是遞增「之前」的舊值，用 state.get("iterations") 讀會
    差一次；直接接受呼叫端已經算好的 current_iter 就不會有這個
    off-by-one 風險，也讓四個呼叫點的行為完全一致。

    pending_token_usage 是這次迭代到目前為止 (Analyzer/Patch 等呼叫) 累積
    的 token 用量——見 core/state.py 的 pending_token_usage 說明。這裡讀出
    後就地併入這次壓縮呼叫自己的用量、寫進 iteration_log，並在回傳值裡把
    pending_token_usage 歸零，讓下一次迭代重新累積。

    Builds the entry to append to attempt_history/iteration_log for this
    (failed) iteration and returns a dict that can be merged into the
    calling node's (apply_patch_node/static_check_node/devops_node/
    qa_node) own return dict with `**` — no node has to re-implement the
    compress-or-not decision or iteration_log assembly itself.

    current_iter is passed in directly by the caller rather than read from
    state: apply_patch_node is where iterations itself gets incremented,
    and the state argument available at that call site still holds the
    pre-increment value, so reading state.get("iterations") there would be
    off by one. Accepting an already-computed current_iter from the caller
    avoids that risk entirely and keeps all four call sites consistent.

    pending_token_usage is this iteration's token usage accumulated so far
    (Analyzer/Patch calls etc.) — see core/state.py's pending_token_usage
    docstring. Folded in here with this compression call's own usage,
    written into iteration_log, and reset to [] in the return value so the
    next iteration starts accumulating fresh.
    """
    token_usage = list(pending_token_usage)
    if current_iter >= CONTEXT_COMPRESSION_THRESHOLD_ITERATION:
        body, usage_entry = _compress_outcome_to_one_sentence(outcome_description)
        if usage_entry is not None:
            token_usage.append(usage_entry)
    else:
        body = outcome_description[:_RAW_LOG_EXCERPT_CHARS]
    return {
        "attempt_history": [f"[Iteration {current_iter}] {body}"],
        "iteration_log": [_build_iteration_log_entry(
            current_iter, compiled=compiled, resolved=False,
            tool_invocation_error=tool_invocation_error, token_usage=token_usage,
            trajectory=trajectory,
        )],
        "pending_token_usage": [],
    }


def record_iteration_success(current_iter: int, pending_token_usage: List[Dict[str, Any]],
                             trajectory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    qa_node 修復成功時的對應函式——成功不需要壓縮摘要 (Patch 不會再被
    呼叫)，但仍然要寫一筆 iteration_log 條目 (Pass@k、迭代次數
    要用)，並歸零 pending_token_usage。

    The success-path counterpart to record_attempt_outcome — a successful
    repair needs no compressed summary (Patch never gets called again), but
    still needs an iteration_log entry (for Pass@k and the iteration
    count) and to reset pending_token_usage.
    """
    return {
        "iteration_log": [_build_iteration_log_entry(
            current_iter, compiled=True, resolved=True,
            tool_invocation_error=False, token_usage=list(pending_token_usage),
            trajectory=trajectory,
        )],
        "pending_token_usage": [],
    }


def route_after_apply_patch(state: ZephyrAgentState) -> str:
    """
    ApplyPatch 套用失敗 (patch_format_error) 時：還有預算就退回 Analyzer
    重新診斷 (patch 格式本身有問題，不是建置/執行期錯誤，維持原本
    "重新走一次完整診斷" 的行為)；預算用完就結束。ApplyPatch 成功一律
    進 StaticCheck。

    When ApplyPatch fails (patch_format_error): if budget remains, go back
    to Analyzer for a fresh diagnosis (the patch's own formatting is
    broken, not a build/runtime error — keeps the original "start a full
    diagnosis pass over" behavior); finish if budget is exhausted.
    ApplyPatch succeeding always proceeds to StaticCheck.
    """
    if state.get("error_type") == "patch_gate_retry":
        return "retry_patch"  # 套用閘門退回 (core/workflow.apply_patch_node) / sent back by the apply gate
    if state.get("error_type") == "patch_format_error":
        return "finish" if state.get("final_status") == "failed_max_retries" else "retry_analyzer"
    return "goto_static_check"


def route_after_static_check(state: ZephyrAgentState) -> str:
    """
    StaticCheck 沒過 (static_check_failed) 時：還有預算就直接退回 Patch
    重新生成——proposal 說的 early-exit-back-to-GeneratePatch，跳過
    Analyzer 是因為錯誤已經很具體 (cppcheck/cmake 的輸出)，不需要 LLM
    再診斷一次；預算用完就結束。StaticCheck 通過一律進 Build。

    When StaticCheck fails (static_check_failed): if budget remains, bounce
    straight back to Patch to regenerate — the proposal's
    early-exit-back-to-GeneratePatch. Skipping Analyzer here is deliberate:
    the error is already concrete (cppcheck/cmake output), no LLM
    re-diagnosis needed; finish if budget is exhausted. StaticCheck passing
    always proceeds to Build.
    """
    if state.get("error_type") == "static_check_failed":
        return "finish" if state.get("final_status") == "failed_max_retries" else "retry_patch"
    return "goto_build"


def route_after_devops(state: ZephyrAgentState) -> str:
    """
    DevOps Expert (west build) 之後：建置成功一律進 QA Expert 執行驗證；
    建置本身失敗 (不是 StaticCheck 攔到的，是真正 west build 才發現的
    編譯/連結/依賴衝突) 維持退回 Analyzer 重新診斷——這是拆分 DevOps/QA
    兩個節點時特意保留的既有行為，不是提案原文寫死的路由 (提案只明確講
    StaticCheck 失敗會跳過 Analyzer)，跟使用者確認過不要在沒有依據的情況
    下自己發明可能影響修復品質的新路由。

    After DevOps Expert (west build): a successful build always proceeds
    to QA Expert for execution; a build failure itself (not something
    StaticCheck already caught — a genuine compile/link/dependency
    conflict only a real west build reveals) still bounces back to
    Analyzer for a fresh diagnosis — deliberately preserved from before
    the DevOps/QA split, not a routing behavior the proposal text
    mandates (it only explicitly states StaticCheck failures skip
    Analyzer); confirmed with the user not to invent a new routing
    behavior that could affect repair quality without that basis.
    """
    if state.get("error_type") == "devops_build_passed":
        return "goto_qa"
    return "finish" if state.get("final_status") == "failed_max_retries" else "retry_analyzer"


def route_after_qa(state: ZephyrAgentState) -> str:
    if state.get("error_type") == "success" or state.get("iterations", 0) >= state.get("max_iterations", 5):
        return "finish"
    return "retry"
