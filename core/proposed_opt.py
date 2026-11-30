# core/proposed_opt.py
"""
Proposed 的架構優化開關與共用函式 (2026-10-31)：
- Patch 不合格不消耗輪次 (core/workflow.apply_patch_node)
- 上下文排序與配額 (agents/patch_expert.select_ordered_context)
- 記住無效的方向 (failure_signature；core/workflow.no_progress_fields)
2026-11-28 起這些優化是 Proposed 唯一的行為 (論文的所有結果都是開啟的)，原本的開關 ZEPHYR_PROPOSED_OPT 和
ZEPHYR_B3_GATE 已移除；關閉時的舊行為留在 tag results-2026-11。這些規則只看 log、patch 和檔案位置，不含任何案例資訊。

Proposed architecture optimizations (2026-10-31): patches that fail the gate do not consume an iteration,
ordered context with quotas, and memory of ineffective directions. Since 2026-11-28 this is Proposed's only
behaviour (every thesis result has it on); the switches ZEPHYR_PROPOSED_OPT and ZEPHYR_B3_GATE were removed and the
old behaviour stays at tag results-2026-11. The rules look only at logs, patches and file locations, never at cases.
"""
import hashlib
import re

# B3 只取套用閘門 (core/baseline_pipelines.run_b3)，讓「迭代」和 Proposed 同義；排序內容和無進展記憶
# 屬於 Proposed 的架構，B3 沒有。B3 gets the apply gate only, so an iteration means the same thing as in
# Proposed; ordered context and no-progress memory stay Proposed's own architecture.
MAX_GATE_RETRIES_PER_ITERATION = 2
RETRIEVAL_CONTEXT_QUOTA_CHARS = 100_000

_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_NUMBER_RE = re.compile(r"\d+")


def failure_signature(log: str) -> str:
    """過濾後 log 的特徵：位址、行號、時間這類數字不算差異，行的順序也不算。
    Signature of a filtered log; addresses, line numbers, timings and line order do not count as differences."""
    lines = {_NUMBER_RE.sub("#", _HEX_RE.sub("HEX", line.strip())) for line in (log or "").splitlines()}
    return hashlib.sha256("\n".join(sorted(lines - {""})).encode()).hexdigest()[:16]
