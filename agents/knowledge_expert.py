# agents/knowledge_expert.py
import logging
from typing import Dict, Any, List
from rag.hybrid_retriever import HybridRetriever
from core.llm_retry import RetrievalDegradedError, record_fallback, strict_fallbacks

logger = logging.getLogger(__name__)

# HybridRetriever 的 BM25 索引是針對單一 workspace_path 的原始碼樹建的，
# 不能用單一全域單例——不同案例的 workspace_path 不同，且
# evaluate.py 在同一個行程裡可能依序處理好幾個不同案例 (--limit N)。用
# workspace_path 當 key，讓同一次修復迴圈內的多次迭代重複使用同一份索引
# (不用每次迭代都重新掃過整棵樹)，但不同案例之間不會互相汙染。
# HybridRetriever's BM25 index is built over a single workspace_path's
# source tree, so it can't be a single global singleton — different cases have different workspace_path values, and
# evaluate.py may process several cases sequentially in one process
# (--limit N). Keyed by workspace_path so multiple iterations of the same
# repair loop reuse the same index (no re-scanning the whole tree every
# iteration), without different cases polluting each other.
_hybrid_retrievers: Dict[str, HybridRetriever] = {}


def get_hybrid_retriever(workspace_path: str) -> HybridRetriever:
    if workspace_path not in _hybrid_retrievers:
        _hybrid_retrievers[workspace_path] = HybridRetriever(workspace_path)
    return _hybrid_retrievers[workspace_path]


def knowledge_expert_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph 節點：用 Hybrid RAG (BM25 + 語意 embedding) 對整個 workspace 的原始碼樹檢索候選檔案。查詢是 Analyzer
    提取的關鍵字；沒有關鍵字時改用最近一次過濾後的 build/run log，和 B2 相同 (2026-10-19 使用者決定)。
    LangGraph node: Hybrid RAG (BM25 + semantic embedding) retrieval of candidate files over the whole workspace's
    source tree. The query is the Analyzer's keywords, or the most recent filtered build/run log when there are none,
    like B2 (user decision 2026-10-19).
    """
    logger.info("--- Starting Knowledge Expert ---")
    keywords = state.get("search_keywords", [])

    retrieved_files: List[str] = []
    workspace_path = state.get("workspace_path", "")
    if workspace_path:
        try:
            hybrid = get_hybrid_retriever(workspace_path)
            # top_k=8 而非更保守的 5——實測 (inject_runtime_fcb_nullcheck)
            # 真正該找到的檔案 (fcb_getnext.c) BM25 排名不錯但語意分數
            # 沒有特別突出，RRF 融合後排到第 8 名，top_k=5 會漏掉它。
            # top_k=8, not a more conservative 5 — empirically
            # (inject_runtime_fcb_nullcheck), the file that should actually
            # be found (fcb_getnext.c) ranks decently on BM25 but not
            # standout on semantic score; after RRF fusion it lands at
            # rank 8, which a top_k=5 would miss.
            # 沒有關鍵字時用最近一次過濾後的 build/run log (last_build_log，不含規格檔還原提醒和 patch 套用失敗訊息)。
            # Without keywords, query with the most recent filtered build/run log (last_build_log, which excludes the
            # restore reminder and patch-application failure text).
            query = " ".join(keywords) if keywords else (state.get("last_build_log") or state.get("current_error_log", ""))
            retrieved_files = hybrid.retrieve(query, top_k=8)
            if retrieved_files:
                logger.info(f"Hybrid RAG (BM25 + semantic) additionally retrieved candidate files: {retrieved_files}")
        except Exception as e:
            # 非評測模式下，檢索失敗時跳過、不讓整個 Knowledge 節點掛掉。
            # Outside evaluation mode a retrieval failure is skipped instead of taking down the Knowledge node.
            # 評測模式下不准退回 (見 core/llm_retry.py 的 strict_fallbacks)。
            # Not allowed in evaluation mode (see core/llm_retry.py's strict_fallbacks).
            if isinstance(e, RetrievalDegradedError):
                raise
            record_fallback("hybrid_retrieval", e)
            if strict_fallbacks():
                raise RetrievalDegradedError(f"Hybrid RAG retrieval failed and strict mode forbids skipping it: {e}") from e
            logger.warning(f"Hybrid RAG retrieval failed, skipping: {e}")

    result: Dict[str, Any] = {"retrieved_files": retrieved_files}

    # first_retrieval_files：只在這是本次案例「第一次」真正執行檢索時寫入
    # (None 代表從未觸發過；一旦被設成任何值，包含空列表 [] 本身，就永遠
    # 不再覆蓋)。檢索指標 (MRR/Recall@k/Top-k) 依確認過的方法論，只
    # 看第一次診斷觸發的檢索結果，不算閉環重試帶來的效果——見
    # core/state.py 的欄位說明。
    # first_retrieval_files: written only if this is the "first" time this
    # case's run has actually performed a retrieval (None means never
    # fired; once set to anything, including an empty list [] itself, it's
    # never overwritten again). Per the confirmed methodology, the retrieval metrics'
    # MRR/Recall@k/Top-k Accuracy only look at the first diagnosis's
    # retrieval result — see core/state.py's field docstring.
    if state.get("first_retrieval_files") is None:
        result["first_retrieval_files"] = retrieved_files

    return result