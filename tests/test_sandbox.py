"""`--sandbox` means isolated or not at all."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from squishy import cli, sandbox
from squishy.api import Squishy
from squishy.errors import SandboxUnavailable
from squishy.tools import fs, shell
from squishy.tools.base import ToolContext

IMAGE = sandbox.DEFAULT_IMAGE


def _only(monkeypatch: pytest.MonkeyPatch, *working: str) -> None:
    monkeypatch.setattr(sandbox, "_probe", lambda name: name in working)


def _ctx(root: Path) -> ToolContext:
    return ToolContext(working_dir=str(root), permission_mode="yolo", use_sandbox=True)


@pytest.mark.parametrize(
    ("working", "expected"),
    [
        (("bwrap", "docker"), "bwrap"),
        (("docker", "podman"), "docker"),
        (("podman",), "podman"),
    ],
)
def test_first_working_backend_wins(monkeypatch, working, expected) -> None:
    _only(monkeypatch, *working)
    assert sandbox.detect_backend(IMAGE) == expected


def test_a_custom_image_needs_a_container_engine(monkeypatch) -> None:
    _only(monkeypatch, "bwrap")
    with pytest.raises(SandboxUnavailable):
        sandbox.detect_backend("my/image:1")


def test_no_backend_is_an_error(monkeypatch) -> None:
    _only(monkeypatch)
    with pytest.raises(SandboxUnavailable, match="bubblewrap"):
        sandbox.detect_backend(IMAGE)


def test_bwrap_argv_isolates(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    argv = sandbox.command_argv("bwrap", "true", tmp_path, tmp_path, IMAGE)
    assert "--unshare-all" in argv and "--clearenv" in argv
    assert argv[-3:] == ["sh", "-c", "true"]
    git_dir = str(tmp_path.resolve() / ".git")
    assert argv[argv.index(git_dir) - 1] == "--ro-bind"


@pytest.mark.parametrize("engine", ["docker", "podman"])
def test_container_argv_isolates(tmp_path: Path, engine: str) -> None:
    (tmp_path / "sub").mkdir()
    argv = sandbox.command_argv(engine, "true", tmp_path, tmp_path / "sub", IMAGE)
    assert argv[:2] == [engine, "run"] and "--network=none" in argv
    assert argv[argv.index("-w") + 1] == "/work/sub"


async def test_run_command_refuses_without_a_backend(monkeypatch, tmp_path) -> None:
    _only(monkeypatch)
    result = await shell._run_command({"command": "touch ran"}, _ctx(tmp_path))
    assert not result.success and "sandbox" in result.error
    assert not (tmp_path / "ran").exists()


def test_api_refuses_without_a_backend(monkeypatch) -> None:
    _only(monkeypatch)
    with pytest.raises(SandboxUnavailable):
        Squishy(use_sandbox=True)


async def test_cli_refuses_without_a_backend(monkeypatch, capsys) -> None:
    _only(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["squishy", "--sandbox", "-m", "hi"])
    with pytest.raises(SystemExit) as exit_info:
        await cli._amain()
    assert exit_info.value.code == 2
    assert "sandbox" in capsys.readouterr().out


async def test_diff_ignores_a_repo_created_inside_the_sandbox(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    result = await fs._show_diff({}, ctx)
    assert not result.success


needs_bwrap = pytest.mark.skipif(
    not sandbox._probe("bwrap"), reason="bubblewrap cannot run here"
)


@needs_bwrap
async def test_bwrap_runs_and_isolates(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    secret = tmp_path / "secret"
    secret.write_text("hunter2")
    ctx = _ctx(root)

    async def run(command: str) -> dict:
        return (await shell._run_command({"command": command}, ctx)).data

    ok = await run("echo hi > made && cat made")
    assert ok["sandboxed"] and ok["stdout"].strip() == "hi"
    assert (root / "made").read_text() == "hi\n"
    assert "hunter2" not in (await run(f"cat {secret}"))["stdout"]
    assert (await run("touch .git/config"))["exit_code"] != 0
    interfaces = (await run("cat /proc/net/dev"))["stdout"]
    assert [line.split(":")[0].strip() for line in interfaces.splitlines()[2:]] == ["lo"]


@needs_bwrap
async def test_bwrap_sees_scratch_files_the_agent_wrote(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    with tempfile.TemporaryDirectory() as scratch:
        script = Path(scratch) / "repro.sh"
        await fs._write_file({"path": str(script), "content": "echo repro\n"}, ctx)
        result = await shell._run_command({"command": f"sh {script}"}, ctx)
    assert result.data["stdout"].strip() == "repro"
