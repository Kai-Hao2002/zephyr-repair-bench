"""build_devops_docker_cmd：指令字串會被 pexpect 按空白切開，路徑含空白也必須正確。不需要 Docker。
build_devops_docker_cmd: pexpect splits the command string like a shell, so paths with spaces must survive. No Docker."""
import os
import sys

from pexpect.utils import split_command_line

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.workflow import build_devops_docker_cmd  # noqa: E402


def _argv(workspace, target_app="tests/app", board="native_sim"):
    cmd, name = build_devops_docker_cmd(workspace, board, target_app)
    return split_command_line(cmd), name


def test_plain_path_layout():
    argv, name = _argv("/tmp/ws")
    assert argv[:6] == ["docker", "run", "--rm", "-i", "--name", name]
    assert argv[argv.index("-v") + 1] == "/tmp/ws:/zephyrproject/zephyr"
    assert argv[argv.index("-w") + 1] == "/zephyrproject/zephyr/tests/app"
    assert argv[-3:] == ["bash", "-c", "west build -b native_sim -d /tmp/build -p always -t run ."]


def test_workspace_path_with_spaces_stays_one_argument():
    argv, _ = _argv("/Users/me/My Runs/ws")
    assert argv[argv.index("-v") + 1] == "/Users/me/My Runs/ws:/zephyrproject/zephyr"
    assert argv[-1] == "west build -b native_sim -d /tmp/build -p always -t run ."


def test_oracle_spawn_failure_raises_the_real_error():
    import pexpect
    import pytest
    from tools.runtime.qemu_oracle import QemuOracle
    with pytest.raises(pexpect.ExceptionPexpect, match="not found"):
        QemuOracle(timeout=2).evaluate("/nonexistent/binary-for-test")
