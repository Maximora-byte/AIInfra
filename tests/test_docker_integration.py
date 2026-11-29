from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from aiinfra.evaluation import DockerSandboxExecutor, RealToolTask
from aiinfra.evaluation.agent_loop import WorkspaceToolExecutor
from aiinfra.templates.qwen38 import ParsedToolCall

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE_DIR = REPO_ROOT / "docker" / "eval-sandbox"
IMAGE_TAG = "aiinfra-eval-sandbox:integration-test"


@pytest.fixture(scope="module")
def built_sandbox_image() -> str:
    """Build docker/eval-sandbox/Dockerfile once for real Docker integration tests."""
    if shutil.which("docker") is None:
        pytest.fail("Docker CLI is not installed or not on PATH")

    build_proc = subprocess.run(
        ["docker", "build", "-t", IMAGE_TAG, str(DOCKERFILE_DIR)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if build_proc.returncode != 0:
        pytest.fail(
            f"Real Docker build failed (daemon offline or build error):\n"
            f"STDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
        )
    return IMAGE_TAG


@pytest.mark.docker
def test_real_docker_sandbox_isolation_patch_network_and_timeout(
    built_sandbox_image: str,
    tmp_path: Path,
) -> None:
    task = RealToolTask(
        task_id="docker-cwe-fix",
        category="security_cwe",
        prompt="Reject negative amounts in withdraw().",
        files={
            "bank.py": (
                "def withdraw(balance: int, amount: int) -> int:\n"
                "    return balance - amount\n"
            )
        },
        verifier_test_file="test_bank.py",
        verifier_test_content=(
            "import pytest\n"
            "from bank import withdraw\n\n"
            "def test_withdraw() -> None:\n"
            "    assert withdraw(100, 40) == 60\n"
            "    with pytest.raises(ValueError):\n"
            "        withdraw(100, -10)\n"
        ),
    )

    sandbox = DockerSandboxExecutor(
        image=built_sandbox_image,
        memory_limit="256m",
        cpu_limit="1.0",
        timeout_seconds=15.0,
    )
    ws_dir = tmp_path / "ws"
    executor = WorkspaceToolExecutor.from_task(task, workspace_dir=ws_dir, sandbox=sandbox)

    # 1. Broken code fails pytest inside --network=none container
    broken_ok, broken_out = executor.run_verifier()
    assert broken_ok is False
    assert "FAILED" in broken_out or "failed" in broken_out

    # 2. Patched code passes pytest inside container
    patch_res = executor.execute(
        ParsedToolCall(
            name="apply_patch",
            arguments={
                "path": "bank.py",
                "old_text": "    return balance - amount\n",
                "new_text": (
                    "    if amount < 0:\n"
                    "        raise ValueError('negative amount')\n"
                    "    return balance - amount\n"
                ),
            },
            raw_xml="",
        )
    )
    assert patch_res.ok is True
    fixed_ok, fixed_out = executor.run_verifier()
    assert fixed_ok is True, f"Expected fixed code to pass in Docker, got:\n{fixed_out}"

    # 3. Outbound network socket/DNS fails inside --network=none container
    net_res = sandbox.run(
        ws_dir,
        [
            "python",
            "-c",
            "import socket; s = socket.create_connection(('1.1.1.1', 80), timeout=2)",
        ],
    )
    assert net_res.exit_code != 0
    assert net_res.timed_out is False

    # 4. sleep 30 with timeout_seconds=2.0 times out cleanly and removes container and temp workspace
    timeout_sandbox = DockerSandboxExecutor(
        image=built_sandbox_image,
        memory_limit="256m",
        cpu_limit="1.0",
        timeout_seconds=2.0,
    )
    with timeout_sandbox.ephemeral_workspace(files={"noop.txt": "1"}) as temp_ws:
        assert temp_ws.exists()
        sleep_res = timeout_sandbox.run(temp_ws, ["python", "-c", "import time; time.sleep(30)"])
        assert sleep_res.timed_out is True
        assert sleep_res.container_cleaned is True
    assert not temp_ws.exists()
