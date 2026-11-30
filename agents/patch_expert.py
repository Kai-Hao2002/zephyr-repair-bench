# agents/patch_expert.py
"""
Patch Expert：根據錯誤日誌，以及範圍限縮過的專案原始碼 (含 Hybrid RAG 檢索出的檔案)，
生成嚴格的 <<<<SEARCH/>>>>REPLACE 修補區塊。

Patch Expert: generates strict <<<<SEARCH/>>>>REPLACE patch blocks from the
error log and a scoped slice of the project's source (including files
retrieved by Hybrid RAG).
"""
import os
import re
from typing import Dict, Any, List, Tuple

from langchain_core.prompts import ChatPromptTemplate

from core.state import ZephyrAgentState
from core.llm_usage import extract_usage, append_usage
from core.llm_provider import PATCH_LLM_TIMEOUT, get_chat_model, get_model_name
from core.llm_retry import call_with_retry
from agents.spec_rule import SPEC_RULE
from core.proposed_opt import RETRIEVAL_CONTEXT_QUOTA_CHARS

_LOG_PATH_PREFIX = "/zephyrproject/zephyr/"
_LOG_EXT_PATH_RE = re.compile(re.escape(_LOG_PATH_PREFIX) + r"([\w\-./]+\.(?:c|h|conf|dts|dtsi|overlay))\b")
_LOG_KCONFIG_PATH_RE = re.compile(re.escape(_LOG_PATH_PREFIX) + r"([\w\-./]+/Kconfig(?:\.\w+)?)\b")
# 相對路徑寫法 (v3 起)：Zephyr 的 Kconfig 警告寫 "(defined at subsys/fs/fcb/Kconfig:10)"，
# ztest/__ASSERT 訊息經 -fmacro-prefix-map 改寫成 "WEST_TOPDIR/zephyr/..." 或
# "ZEPHYR_BASE/..."。v2 只認絕對路徑，kconfig 案例中有 14/20 的 log 寫出了注入檔
# 卻沒被收進上下文，沒有檢索的 B3 因此 0/20 (見 eval_runs/v2/analysis/failure_report.html 3.4)。
# Relative path forms (from v3): Kconfig's "(defined at subsys/fs/fcb/Kconfig:10)" and
# macro-prefix-mapped "WEST_TOPDIR/zephyr/..." / "ZEPHYR_BASE/..." locations. v2 only took
# absolute paths, so 14/20 kconfig logs named the injected file but it never reached the
# context (B3, which has no retrieval, scored 0/20).
_LOG_RELATIVE_PATH_RES = (
    re.compile(r"\(defined at ([\w\-./]+):\d+\)"),
    re.compile(r"\bWEST_TOPDIR/zephyr/([\w\-./]+?):\d+"),
    re.compile(r"\bZEPHYR_BASE/([\w\-./]+?):\d+"),
)

# 若比對出來的檔案總大小仍然偏大 (例如 target_app 本身就是個檔案很多的大型
# app)，設一個保守上限並截斷，寧可讓 Patch 用不完整的上下文重試，也不要
# 重演「整棵 zephyr 樹被塞進單一次呼叫、直接打穿供應商配額」的事故 (見
# collect_relevant_context_paths 的說明)。
# If the matched files' total size is still large (e.g. target_app itself
# happens to be a big app with many files), cap it and truncate rather than
# risk repeating the "the whole zephyr tree in one call" quota-blowing
# incident (see collect_relevant_context_paths's docstring).
MAX_PATCH_CONTEXT_CHARS = 300_000


def _is_context_source_file(filename: str) -> bool:
    # 讀取 C 原始碼、設定檔，以及 Kconfig/DTS 檔案——後者原本被漏掉，導致
    # 這個 pipeline 結構性地看不到、修不了 kconfig/dts/compound 類別的
    # 資料集案例 (無論底層 LLM 能力如何)，見 part 27 稽核 finding 5。
    # Kconfig 檔案本身通常沒有副檔名 (檔名就是 "Kconfig" 或
    # "Kconfig.<driver>")，DTS 則用 .dts/.dtsi/.overlay。
    # Also read Kconfig/DTS files — previously missing, which made this
    # pipeline structurally blind to (and incapable of fixing)
    # kconfig/dts/compound-category dataset cases regardless of the
    # underlying LLM's ability; see part 27 audit finding 5. Kconfig files
    # themselves usually have no extension (named "Kconfig" or
    # "Kconfig.<driver>"); DTS uses .dts/.dtsi/.overlay.
    return (filename.endswith(".c") or filename.endswith(".conf") or filename == "CMakeLists.txt"
            or filename == "Kconfig" or filename.startswith("Kconfig.")
            or filename.endswith((".dts", ".dtsi", ".overlay")))


def collect_relevant_context_paths(workspace_path: str, target_app: str, error_log: str,
                                     retrieved_files: List[str] = None) -> List[str]:
    """
    決定要餵給 Patch LLM 哪些檔案的內容——不能 os.walk 整個 workspace_path：
    workspace_path 是完整的 Zephyr checkout，對真實資料集案例來說是 3.7 萬
    個檔案、11MB+ 文字，單一次呼叫就會打穿 LLM 供應商的 token 配額 (2026-08-30
    實測：inject_c_hello_world_brace 這種最簡單的案例都能把免費層 2,000,000
    token/分鐘的額度直接打爆)。

    改成只收三種來源：
    1. current_error_log 裡明確以 /zephyrproject/zephyr/... 開頭提到的檔案
       路徑 (編譯期錯誤 — c_syntax/kconfig/dts 這幾類 — gcc/CMake 的診斷
       訊息一定會用容器內的絕對路徑指出出錯的檔案)。
    2. target_app 目錄本身 (含子目錄) 底下的原始碼/設定檔——通常是個位數
       到幾十個檔案，遠比整棵樹小得多。
    3. retrieved_files：Knowledge Expert 的 Hybrid RAG (BM25 + 語意
       embedding，見 rag/hybrid_retriever.py) 額外檢索出的候選檔案。

    第 3 種來源是為了補上前兩種的已知定位缺口 (2026-08-30/31 兩次真實
    pilot 都踩到)：
    - runtime_crash 這類日誌只有 "Segmentation fault" 之類崩潰特徵、完全
      沒有檔案路徑可循的案例 (`inject_runtime_fcb_nullcheck`)。
    - 就算日誌裡有路徑，也可能只是 Zephyr 產生出來的通用巨集標頭檔
      (`include/zephyr/devicetree.h` 之類)，不是真正該改的 Kconfig/DTS
      原始檔 (`inject_compound_adc_emul_kconfig_dts`)。
    這兩種情況，前兩種來源都定位不到真正該修的檔案 (通常在 target_app 之外
    的 drivers/subsys/boards 裡)；retrieved_files 用 Analyzer 提取的
    search_keywords 對整棵樹做內容檢索，不依賴日誌裡有沒有路徑線索。

    Decides which files' content to feed the Patch LLM — can't os.walk the
    entire workspace_path: workspace_path is a full Zephyr checkout, which
    for a real dataset case means ~38k files / 11MB+ of text, enough to
    blow through an LLM provider's token quota in a single call (confirmed
    2026-08-30: even the simplest case, inject_c_hello_world_brace, maxed
    out the free tier's 2,000,000 tokens/minute limit outright).

    Now sourced from three places:
    1. File paths explicitly mentioned in current_error_log as
       /zephyrproject/zephyr/... (build-time errors — c_syntax/kconfig/dts
       — gcc/CMake diagnostics always cite the failing file by its absolute
       in-container path).
    2. target_app's own directory tree — typically single digits to a few
       dozen files, far smaller than the whole tree.
    3. retrieved_files: candidate files Knowledge Expert's Hybrid RAG
       (BM25 + semantic embedding, see rag/hybrid_retriever.py)
       additionally retrieved.

    Source 3 closes the known localization gap the first two sources have
    (hit by two real pilots on 2026-08-30/31):
    - runtime_crash logs that are just a crash signature ("Segmentation
      fault") with no file path at all (`inject_runtime_fcb_nullcheck`).
    - Logs that do cite a path, but it's one of Zephyr's generated,
      generic DT-macro headers (`include/zephyr/devicetree.h`, etc.), not
      the actual Kconfig/DTS source responsible
      (`inject_compound_adc_emul_kconfig_dts`).
    In both cases the first two sources can't locate the real file to fix
    (usually outside target_app, in drivers/subsys/boards); retrieved_files
    searches the whole tree's content using the Analyzer's
    search_keywords, without depending on the log containing a path clue.
    """
    candidates = set()
    candidates.update(_LOG_EXT_PATH_RE.findall(error_log))
    candidates.update(_LOG_KCONFIG_PATH_RE.findall(error_log))
    for rel_re in _LOG_RELATIVE_PATH_RES:
        candidates.update(rel_re.findall(error_log))
    candidates.update(retrieved_files or [])

    target_app_dir = os.path.join(workspace_path, target_app)
    if os.path.isdir(target_app_dir):
        for root, dirs, files in os.walk(target_app_dir):
            for file in files:
                if _is_context_source_file(file):
                    candidates.add(os.path.relpath(os.path.join(root, file), workspace_path))

    # 只留下真的存在於這次 workspace 裡的路徑 (日誌裡提到的路徑可能因為
    # 之前的 patch 已經被改名/刪除)。
    # Only keep paths that genuinely exist in this workspace (a log-cited
    # path may have been renamed/deleted by an earlier patch attempt).
    return sorted(p for p in candidates if os.path.isfile(os.path.join(workspace_path, p)))


def _log_cited_paths(error_log: str) -> List[str]:
    """log 提到的路徑，依第一次出現的位置排序。Paths cited in the log, in order of first appearance."""
    hits = []
    for pattern in (_LOG_EXT_PATH_RE, _LOG_KCONFIG_PATH_RE) + _LOG_RELATIVE_PATH_RES:
        hits.extend((m.start(), m.group(1)) for m in pattern.finditer(error_log))
    return list(dict.fromkeys(path for _, path in sorted(hits)))


def select_ordered_context(workspace_path: str, target_app: str, error_log: str, retrieved_files: List[str] = None,
                           limit: int = MAX_PATCH_CONTEXT_CHARS,
                           retrieval_quota: int = RETRIEVAL_CONTEXT_QUOTA_CHARS) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """
    依重要性放檔案 (2026-10-31)：log 提到的檔案、target_app、檢索結果 (照排名)。
    檢索結果另有配額；單一檔案放不下時略過，繼續放下一個，不像字母排序版本到上限就整批停止。
    Files by importance: log-cited, target_app, retrieved (by rank). Retrieved files have their own quota; a
    file that does not fit is skipped and the next one still gets a chance, unlike the alphabetical version
    that stops at the limit.
    """
    app_files = []
    target_app_dir = os.path.join(workspace_path, target_app)
    for root, dirs, files in os.walk(target_app_dir):
        app_files.extend(os.path.relpath(os.path.join(root, f), workspace_path) for f in files if _is_context_source_file(f))
    tiers = (("log", _log_cited_paths(error_log), limit), ("target_app", sorted(app_files), limit),
             ("retrieved", list(retrieved_files or []), retrieval_quota))
    chosen, seen, total = [], set(), 0
    stats = {"included": {}, "skipped": []}
    for tier, paths, tier_limit in tiers:
        tier_total = 0
        for rel_path in paths:
            filepath = os.path.join(workspace_path, rel_path)
            if rel_path in seen or not os.path.isfile(filepath):
                continue
            seen.add(rel_path)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                continue
            if total + len(content) > limit or tier_total + len(content) > tier_limit:
                stats["skipped"].append(rel_path)
                continue
            chosen.append((rel_path, content))
            total += len(content)
            tier_total += len(content)
        stats["included"][tier] = tier_total
    return chosen, stats


def patch_node(state: ZephyrAgentState) -> Dict[str, Any]:
    print("\n🛠️ [LLM Patch] Generating precise patch blocks...")

    # timeout 見 core/llm_provider.PATCH_LLM_TIMEOUT (也見 agents/analyzer.py 的說明，這裡的上限拉長是因為送進去
    # 的上下文可能到 300k 字元，真正生成花的時間本來就比分類任務長，
    # 120 秒可能連正常、沒卡住的請求都會誤殺)。
    # Timeout: see core/llm_provider.PATCH_LLM_TIMEOUT (and agents/analyzer.py; longer here because the context
    # sent in can be up to 300k chars — genuine generation legitimately
    # takes longer than a classification task, and 120s risked cutting off
    # requests that weren't actually hung).
    llm = get_chat_model(role="pro", temperature=0, timeout=PATCH_LLM_TIMEOUT)

    # 動態讀取專案內的原始碼檔案，提供給 LLM 作為上下文——範圍限縮邏輯見
    # collect_relevant_context_paths。
    workspace_path = state.get("workspace_path", "")
    target_app = state.get("target_app", ".")
    error_log = state.get("current_error_log", "")
    project_files_content = ""
    context_stats: Dict[str, Any] = {}
    if os.path.exists(workspace_path):
        chosen, context_stats = select_ordered_context(workspace_path, target_app, error_log, state.get("retrieved_files", []))
        project_files_content = "".join(f"\n--- {rel_path} ---\n{content}\n" for rel_path, content in chosen)

    # 跨迭代記憶——見 agents/supervisor.py 的 record_attempt_outcome 與
    # core/state.py 的 attempt_history 說明：沒有這段之前，Patch 完全不
    # 知道前幾次已經試過什麼、為什麼沒用，實測觀察到 LLM 會在同一批看得到
    # 的檔案間反覆打轉。列進 prompt 讓它至少知道「這幾個方向已經證明
    # 無效」。
    # Cross-iteration memory — see agents/supervisor.py's
    # record_attempt_outcome and core/state.py's attempt_history for the
    # rationale: without this, Patch had zero memory of what earlier
    # iterations tried or why they failed, and was observed empirically to
    # circle between the same visible files. Listed in the prompt so it at
    # least knows which directions are already shown not to work.
    attempt_history = state.get("attempt_history", [])
    attempt_history_text = "\n".join(attempt_history) if attempt_history else "(This is the first attempt; there is no history yet.)"
    if state.get("ineffective_attempts"):
        attempt_history_text += ("\n\n[Directions shown not to work: the failure stayed the same after these edits]\n"
                                 + "\n".join(state["ineffective_attempts"]))

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a top-tier embedded software engineer specializing in fixing Zephyr RTOS code.
Based on the error log and the provided project source code, output the fix.

[STRICT FORMAT REQUIREMENTS]
You must modify files using the following SEARCH/REPLACE block format.
Never wrap the blocks in ``` code fences.
The code inside the SEARCH block must match the original file EXACTLY (including indentation).

<relative path of the file>
<<<<<<<< SEARCH
<original code to be replaced>
========
<new code after the fix>
>>>>>>>> REPLACE

""" + SPEC_RULE),
        ("human", """[Patches attempted earlier and their outcomes]
{attempt_history}
(How to read this: if a record says the patch application failed, the text of the SEARCH block did not match the file content character for character, so the source code was not modified at all. Re-check character by character, including indentation, against the latest source code below; the direction of the change is not necessarily wrong, so there is no need to switch direction because of it. If a record says the patch was applied but the build/run still failed, that direction has been shown not to work; please try a different approach or a different file. Always write SEARCH blocks against the current source code below: if changes from an earlier patch do not appear there, they were reverted or never applied.)

[Current project source and configuration file contents]
{project_files}

[Current error log]
{error_log}

Please start generating the patch blocks:""")
    ])

    chain = prompt | llm
    response = call_with_retry(lambda: chain.invoke({
        "attempt_history": attempt_history_text,
        "project_files": project_files_content,
        "error_log": state.get("current_error_log", "")
    }), what="patch_expert")

    # gemini-3.x 的 content 可能是 content block 的 list (含 thinking/signature)，.text 只取文字部分
    # gemini-3.x may return content as a list of blocks (thinking/signature); .text keeps only the text
    patch_text = str(response.text)
    usage_entry = extract_usage(response, node="patch_expert", model=get_model_name("pro"))
    print("   ↳ Patch blocks generated successfully!")
    return {
        "patch_content": patch_text,
        "context_stats": context_stats,
        "messages": ["Patch Expert generated a patch."],
        "pending_token_usage": append_usage(state.get("pending_token_usage", []), usage_entry),
    }
