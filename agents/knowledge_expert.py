# agents/knowledge_expert.py
"""
Knowledge Expert：用 Hybrid RAG (BM25 + 語意 embedding，見 rag/hybrid_retriever.py) 對整個 workspace 的原始碼樹
檢索候選檔案。hybrid_retrieve() 是 Proposed、B2、B3 共用的檢索呼叫 (同一個檢索器、top_k=8、同樣的失敗處理)，
三者在檢索上沒有差異。

Knowledge Expert: Hybrid RAG (BM25 + semantic embedding, see rag/hybrid_retriever.py) retrieval of candidate files
over the whole workspace's source tree. hybrid_retrieve() is the retrieval call Proposed, B2 and B3 share (same
retriever, top_k=8, same failure handling), so retrieval does not differ between them.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

from rag.hybrid_retriever import HybridRetriever
from core.llm_retry import RetrievalDegradedError, record_fallback, strict_fallbacks

logger = logging.getLogger(__name__)

# top_k=8 而非更保守的 5：實測 (inject_runtime_fcb_nullcheck) 真正該找到的檔案 (fcb_getnext.c) BM25 排名不錯但
# 語意分數沒有特別突出，RRF 融合後排到第 8 名，top_k=5 會漏掉它。
# top_k=8, not a more conservative 5: empirically (inject_runtime_fcb_nullcheck), the file that should be found
# (fcb_getnext.c) ranks decently on BM25 but not standout on semantic score; after RRF fusion it lands at rank 8,
# which top_k=5 would miss.
RETRIEVAL_TOP_K = 8

# BM25 索引是針對單一 workspace_path 的原始碼樹建的。同一個案例的多次迭代沿用同一份索引 (不用每次都重新掃過
# 整棵樹)；案例是依序執行的，所以只保留最近一個 workspace 的索引，換案例時舊的索引就釋放掉
# (evaluate.py --limit N 在同一個行程裡依序跑 N 個案例，全部留著會讓記憶體一直增加)。
# The BM25 index is built over a single workspace_path's source tree. The iterations of one case reuse it (no
# re-scanning the tree every time); cases run sequentially, so only the most recent workspace's index is kept and
# the old one is released when the case changes (evaluate.py --limit N runs N cases in one process, and keeping
# them all would grow memory without bound).
_cached_retriever: Optional[Tuple[str, HybridRetriever]] = None


def get_hybrid_retriever(workspace_path: str) -> HybridRetriever:
    global _cached_retriever
    if _cached_retriever is None or _cached_retriever[0] != workspace_path:
        _cached_retriever = None  # 先釋放舊索引再建新的 / release the old index before building the new one
        _cached_retriever = (workspace_path, HybridRetriever(workspace_path))
    return _cached_retriever[1]


def hybrid_retrieve(workspace_path: str, query: str) -> List[str]:
    """
    Proposed、B2、B3 共用的 Hybrid RAG 檢索。非評測模式下，檢索失敗就跳過 (回傳 [])，不讓整個節點掛掉；
    評測 (strict) 模式下不准跳過，拋出 RetrievalDegradedError (見 core/llm_retry.py 的 strict_fallbacks)。
    The Hybrid RAG retrieval Proposed, B2 and B3 share. Outside evaluation mode a retrieval failure is skipped
    (returns []) instead of taking down the node; in evaluation (strict) mode skipping is not allowed and it raises
    RetrievalDegradedError (see core/llm_retry.py's strict_fallbacks).
    """
    try:
        return get_hybrid_retriever(workspace_path).retrieve(query, top_k=RETRIEVAL_TOP_K)
    except Exception as e:
        if isinstance(e, RetrievalDegradedError):
            raise
        record_fallback("hybrid_retrieval", e)
        if strict_fallbacks():
            raise RetrievalDegradedError(f"Hybrid RAG retrieval failed and strict mode forbids skipping it: {e}") from e
        logger.warning(f"Hybrid RAG retrieval failed, skipping: {e}")
        return []


def knowledge_expert_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph 節點：查詢是 Analyzer 提取的關鍵字；沒有關鍵字時改用最近一次過濾後的 build/run log，和 B2 相同。
    LangGraph node: the query is the Analyzer's keywords, or the most recent filtered build/run log when there are
    none, like B2.
    """
    logger.info("--- Starting Knowledge Expert ---")
    keywords = state.get("search_keywords", [])

    retrieved_files: List[str] = []
    workspace_path = state.get("workspace_path", "")
    if workspace_path:
        # 沒有關鍵字時用最近一次過濾後的 build/run log (last_build_log，不含規格檔還原提醒和 patch 套用失敗訊息)。
        # Without keywords, query with the most recent filtered build/run log (last_build_log, which excludes the
        # restore reminder and patch-application failure text).
        query = " ".join(keywords) if keywords else (state.get("last_build_log") or state.get("current_error_log", ""))
        retrieved_files = hybrid_retrieve(workspace_path, query)
        if retrieved_files:
            logger.info(f"Hybrid RAG (BM25 + semantic) additionally retrieved candidate files: {retrieved_files}")

    result: Dict[str, Any] = {"retrieved_files": retrieved_files}

    # first_retrieval_files：只在這個案例第一次真正執行檢索時寫入 (None 代表從未檢索過；一旦設成任何值，包含空列表
    # []，就不再覆寫)。檢索指標 (MRR/Recall@k/Top-k) 只看第一次診斷觸發的檢索結果，不算閉環重試帶來的改善，
    # 見 core/state.py 的欄位說明。
    # first_retrieval_files: written only the first time this case actually retrieves (None means never; once set
    # to anything, an empty list [] included, it is never overwritten). The retrieval metrics (MRR/Recall@k/Top-k)
    # only look at the first diagnosis's retrieval, not at what closed-loop retries add; see core/state.py.
    if state.get("first_retrieval_files") is None:
        result["first_retrieval_files"] = retrieved_files

    return result
