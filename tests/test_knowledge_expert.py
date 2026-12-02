"""Knowledge Expert (Hybrid RAG only, Graph RAG removed 2026-11-16): query choice and that the
Patch/Analyzer prompts no longer mention graph retrieval. Run: python tests/test_knowledge_expert.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.knowledge_expert as ke  # noqa: E402


class _Fake:
    def __init__(self):
        self.queries = []

    def retrieve(self, query, top_k=8):
        self.queries.append((query, top_k))
        return ["subsys/x/a.c"]


def _run(state):
    fake = _Fake()
    orig = ke.get_hybrid_retriever
    ke.get_hybrid_retriever = lambda ws: fake
    try:
        return ke.knowledge_expert_node(state), fake
    finally:
        ke.get_hybrid_retriever = orig


def test_keywords_are_the_query():
    out, fake = _run({"search_keywords": ["ZBUS", "chan"], "workspace_path": "/tmp/x"})
    assert fake.queries == [("ZBUS chan", 8)]
    assert out == {"retrieved_files": ["subsys/x/a.c"], "first_retrieval_files": ["subsys/x/a.c"]}


def test_no_keywords_uses_filtered_log():
    _, fake = _run({"search_keywords": [], "workspace_path": "/tmp/x", "last_build_log": "boom",
                    "current_error_log": "raw"})
    assert fake.queries[0][0] == "boom"


def test_first_retrieval_not_overwritten():
    out, _ = _run({"search_keywords": ["A"], "workspace_path": "/tmp/x", "first_retrieval_files": []})
    assert "first_retrieval_files" not in out


def test_retriever_cache_keeps_only_the_latest_workspace():
    built = []

    class _Retriever:
        def __init__(self, ws):
            built.append(ws)

    orig_cls, orig_cache = ke.HybridRetriever, ke._cached_retriever
    ke.HybridRetriever, ke._cached_retriever = _Retriever, None
    try:
        a = ke.get_hybrid_retriever("/ws/a")
        assert ke.get_hybrid_retriever("/ws/a") is a  # 同一個案例沿用索引 / reused within a case
        b = ke.get_hybrid_retriever("/ws/b")
        assert b is not a and ke._cached_retriever == ("/ws/b", b)  # 舊索引已釋放 / old index released
        assert built == ["/ws/a", "/ws/b"]
    finally:
        ke.HybridRetriever, ke._cached_retriever = orig_cls, orig_cache


def test_patch_prompt_has_no_graph_section():
    src = open(os.path.join(os.path.dirname(ke.__file__), "patch_expert.py")).read()
    assert "knowledge graph" not in src.lower() and "retrieved_context" not in src


def test_analyzer_prompt_has_no_graph_wording():
    src = open(os.path.join(os.path.dirname(ke.__file__), "analyzer.py")).read()
    assert "graph retrieval" not in src.lower() and "圖譜" not in src


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
