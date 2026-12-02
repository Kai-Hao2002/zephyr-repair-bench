# agents/analyzer.py
"""
Analyzer Expert：解讀 DevOps 傳回的精簡錯誤日誌，決定要用哪些關鍵字檢索程式碼
(Hybrid RAG；2026-11-16 起 prompt 不再提圖檢索)。

Analyzer Expert: interprets the compressed error log DevOps hands back,
decides which keywords to retrieve code with (Hybrid RAG; graph wording
removed from the prompt 2026-11-16).
"""
from typing import Dict, Any, List

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from core.state import ZephyrAgentState
from core.llm_usage import append_usage, extract_usage, parsed_output
from core.llm_provider import get_chat_model, get_model_name
from core.llm_retry import call_with_retry


class AnalyzerOutput(BaseModel):
    """Analyze a build error and decide the next action."""
    reasoning: str = Field(description="Briefly explain what you think caused the error, and why code retrieval is or is not needed.")
    search_keywords: List[str] = Field(
        description="If Kconfig symbols or DTS nodes should be retrieved, list the exact keywords (e.g. ['I2C', 'bme280']). For a plain C syntax error, return an empty list []."
    )
    error_category: str = Field(description="Classify the error as one of: 'kconfig', 'dts', 'c_syntax', 'cmake', 'other'")


def analyzer_node(state: ZephyrAgentState) -> Dict[str, Any]:
    print(f"\n🧠 [LLM Analyzer] Analyzing the log of iteration {state['iterations']}...")

    # role="fast"：便宜快速的模型，適合分類任務 (見 core/llm_provider.py)。
    # timeout=120：實測 2026-09-01，Gemini API 呼叫偶爾會完全沒有回應，
    # 沒設 timeout 的話呼叫端會無限期卡住 (曾讓一次 B3 baseline pilot 卡了
    # 1 小時 44 分鐘才被手動砍掉)。120 秒對這裡的分類任務綽綽有餘。
    # role="fast": a cheap, fast model suited to classification (see
    # core/llm_provider.py). timeout=120: confirmed 2026-09-01 that Gemini
    # API calls can hang with no response at all; without a timeout the
    # caller blocks indefinitely (once left a B3 baseline pilot hung for
    # 1h44m before being killed by hand). 120s is generous for this
    # classification-sized task.
    llm = get_chat_model(role="fast", temperature=0.1, timeout=120)
    # include_raw=True：預設的 with_structured_output 只回傳解析好的
    # pydantic 物件，拿不到底層 AIMessage 的 usage_metadata (RQ4 的 Token
    # Efficiency 需要這個)。改成回傳 {"raw","parsed","parsing_error"}。
    # include_raw=True: the default with_structured_output only returns the
    # parsed pydantic object, losing access to the underlying AIMessage's
    # usage_metadata (needed for RQ4's Token Efficiency). Switches the
    # return shape to {"raw", "parsed", "parsing_error"}.
    structured_llm = llm.with_structured_output(AnalyzerOutput, include_raw=True)

    # 決策規則只有原始設計 (2026-08-31) 的兩條。2026-09-03 曾依 v2 試跑案例加入「undeclared/undefined reference
    # 通常是 CONFIG 被關掉或 DTS 節點被移除」(附一個資料集案例當範例) 和「或明顯的拼字錯誤」，2026-10-18 拿掉：
    # 前者列舉的正是資料集的注入方式，範例也來自資料集，違反「不根據資料集案例調整 Proposed」的原則。
    # Only the two decision rules of the original design (2026-08-31). Rules added on 2026-09-03 from v2 pilot
    # cases ("undeclared/undefined reference usually means a CONFIG was turned off or a DTS node removed", with a
    # dataset case as the example, and "or an obvious misspelling") were removed on 2026-10-18: the former
    # enumerated the dataset's injection families and its example came from the dataset, against the principle of
    # not tuning Proposed on dataset cases.
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a senior Zephyr RTOS debugging expert.
Your task is to analyze a compressed build or runtime error log.

Decision rules:
1. If the error involves hardware, peripherals, or undefined macros (such as DT_NODELABEL), code retrieval is needed. Extract the exact component names as search_keywords.
2. If the error is a plain C syntax error (such as a missing semicolon or bracket), code retrieval is not needed; search_keywords must be the empty list []."""),
        ("human", "Here is the current error log of my project:\n{error_log}")
    ])

    chain = prompt | structured_llm
    raw_output = call_with_retry(lambda: chain.invoke({"error_log": state.get("current_error_log", "")}), what="analyzer")
    result: AnalyzerOutput = parsed_output(raw_output, what="analyzer")
    usage_entry = extract_usage(raw_output["raw"], node="analyzer", model=get_model_name("fast"))

    print(f"   ↳ Reasoning: {result.reasoning}")
    print(f"   ↳ Extracted keywords: {result.search_keywords}")

    return {
        "search_keywords": result.search_keywords,
        "analyzer_diagnosis": {
            "iteration": state.get("iterations", 0) + 1,
            "reasoning": result.reasoning,
            "error_category": result.error_category,
            "search_keywords": result.search_keywords,
        },
        "pending_token_usage": append_usage(state.get("pending_token_usage", []), usage_entry),
    }
