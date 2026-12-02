"""core.workspace 的單元測試，不需要 Docker。Unit tests for core.workspace; no Docker needed."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import workspace as ws  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET = "dataset/scripts/injection_assets/rtio_workq_null_req_test/main.c"


def test_repo_root_is_the_repository():
    assert os.path.isfile(os.path.join(ws._REPO_ROOT, "evaluate.py"))
    assert os.path.isfile(ws.MUTATE_SCRIPT_HOST_PATH)


@pytest.mark.parametrize("cwd", ["repo", "elsewhere"])
def test_relative_path_resolves_to_absolute_repo_file(cwd, tmp_path, monkeypatch):
    # docker -v 會把相對路徑當成 volume 名稱，所以不論從哪裡執行都要拿到絕對路徑。
    # docker -v takes a relative path for a volume name, so the result must be absolute from any cwd.
    monkeypatch.chdir(REPO if cwd == "repo" else tmp_path)
    path = ws.resolve_extra_file_host_path(ASSET)
    assert os.path.isabs(path) and path == os.path.join(REPO, ASSET) and os.path.isfile(path)


def test_existing_absolute_path_is_kept():
    path = os.path.join(REPO, ASSET)
    assert ws.resolve_extra_file_host_path(path) == path


def test_stale_absolute_path_is_rerooted_under_repo(tmp_path):
    stale = os.path.join(str(tmp_path), "old-location", ASSET)
    assert ws.resolve_extra_file_host_path(stale) == os.path.join(REPO, ASSET)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ws.resolve_extra_file_host_path("dataset/scripts/injection_assets/no_such_case/main.c")
    with pytest.raises(FileNotFoundError):
        ws.resolve_extra_file_host_path(os.path.join(str(tmp_path), "unrelated.c"))


def test_escape_operator_backslash_escapes_shell_characters():
    assert ws.escape_operator("thread_priority_swap:K_PRIO_PREEMPT(0):K_PRIO_PREEMPT(1)") == \
        r"thread_priority_swap:K_PRIO_PREEMPT\(0\):K_PRIO_PREEMPT\(1\)"
    assert ws.escape_operator("plain_op-1.c/x:y") == "plain_op-1.c/x:y"
