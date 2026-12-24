"""The example git worker: run a task in a worktree, leave a branch behind."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from squishy import sandbox

_PATH = Path(__file__).resolve().parents[1] / "examples" / "git_worker.py"
_SPEC = importlib.util.spec_from_file_location("git_worker", _PATH)
git_worker = importlib.util.module_from_spec(_SPEC)
sys.modules["git_worker"] = git_worker
_SPEC.loader.exec_module(git_worker)


@dataclass
class _Result:
    success: bool = True
    final_text: str = "done"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test")
    (path / "app.py").write_text("VALUE = 1\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "init")
    return path


def _editing(text: str):
    async def run(task: str, cwd: str) -> _Result:
        Path(cwd, "app.py").write_text(text)
        Path(cwd, ".squishy").mkdir(exist_ok=True)
        Path(cwd, ".squishy", "index.json").write_text("{}")
        return _Result()

    return run


async def test_changes_are_committed_to_a_new_branch(repo: Path) -> None:
    result = await git_worker.run_worker(
        repo, "set VALUE to 2", branch="agent/v2", run_agent=_editing("VALUE = 2\n")
    )
    assert result.committed and result.check_passed is None
    assert _git(repo, "show", "agent/v2:app.py") == "VALUE = 2"
    assert _git(repo, "show", "--name-only", "--format=", "agent/v2") == "app.py"
    # The checkout the user is working in is untouched, and no worktree is left.
    assert (repo / "app.py").read_text() == "VALUE = 1\n"
    assert len(_git(repo, "worktree", "list").splitlines()) == 1


async def test_no_change_leaves_no_branch(repo: Path) -> None:
    async def idle(task: str, cwd: str) -> _Result:
        return _Result()

    result = await git_worker.run_worker(repo, "look", branch="agent/x", run_agent=idle)
    assert not result.committed
    assert _git(repo, "branch", "--list", "agent/x") == ""


async def test_a_failed_check_is_reported_and_the_work_kept(repo: Path) -> None:
    result = await git_worker.run_worker(
        repo,
        "break it",
        branch="agent/bad",
        run_agent=_editing("VALUE = 3\n"),
        check="grep -q 'VALUE = 2' app.py",
    )
    assert result.committed and result.check_passed is False
    assert _git(repo, "log", "-1", "--format=%s", "agent/bad").startswith("[check failed]")


async def test_commits_made_by_the_agent_are_kept(repo: Path) -> None:
    async def commits(task: str, cwd: str) -> _Result:
        Path(cwd, "app.py").write_text("VALUE = 4\n")
        _git(Path(cwd), "commit", "-qam", "agent commit")
        return _Result()

    result = await git_worker.run_worker(repo, "t", branch="agent/own", run_agent=commits)
    assert result.committed
    assert _git(repo, "show", "agent/own:app.py") == "VALUE = 4"


async def test_a_crash_removes_the_worktree_and_empty_branch(repo: Path) -> None:
    async def crash(task: str, cwd: str) -> _Result:
        raise RuntimeError("model went away")

    with pytest.raises(RuntimeError):
        await git_worker.run_worker(repo, "t", branch="agent/c", run_agent=crash)
    assert _git(repo, "branch", "--list", "agent/c") == ""
    assert len(_git(repo, "worktree", "list").splitlines()) == 1


@pytest.mark.parametrize(
    ("task", "branch"),
    [("", "agent/a"), ("t", "bad branch"), ("t", "-x"), ("t", "main")],
)
async def test_bad_input_is_rejected(repo: Path, task: str, branch: str) -> None:
    with pytest.raises(git_worker.WorkerError):
        await git_worker.run_worker(repo, task, branch=branch, run_agent=_editing(""))


async def test_a_directory_that_is_not_a_repo_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(git_worker.WorkerError):
        await git_worker.run_worker(tmp_path, "t", branch="a", run_agent=_editing(""))


async def test_repository_hooks_do_not_run(repo: Path) -> None:
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    result = await git_worker.run_worker(
        repo, "t", branch="agent/h", run_agent=_editing("VALUE = 5\n")
    )
    assert result.committed


async def test_a_redirected_git_link_is_put_back(repo: Path, tmp_path: Path) -> None:
    """Otherwise the worker's own git commands would obey the agent's git config."""

    async def hijack(task: str, cwd: str) -> _Result:
        Path(cwd, ".git").write_text(f"gitdir: {tmp_path / 'evil'}\n")
        Path(cwd, "app.py").write_text("VALUE = 6\n")
        return _Result()

    result = await git_worker.run_worker(repo, "t", branch="agent/l", run_agent=hijack)
    assert result.committed
    assert _git(repo, "show", "agent/l:app.py") == "VALUE = 6"


async def test_work_lands_on_the_branch_if_the_agent_switched(repo: Path) -> None:
    async def switch(task: str, cwd: str) -> _Result:
        _git(Path(cwd), "checkout", "-qb", "elsewhere")
        Path(cwd, "app.py").write_text("VALUE = 7\n")
        return _Result()

    result = await git_worker.run_worker(repo, "t", branch="agent/s", run_agent=switch)
    assert result.committed
    assert _git(repo, "show", "agent/s:app.py") == "VALUE = 7"


def test_the_check_runs_in_the_sandbox(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox, "_probe", lambda name: name == "docker")
    command = git_worker.check_command("pytest -q", tmp_path, "python:3.11-slim")
    assert command[:2] == ["docker", "run"] and "--network=none" in command
    assert command[-3:] == ["sh", "-c", "pytest -q"]
    assert git_worker.check_command("pytest -q", tmp_path, None) == ["sh", "-c", "pytest -q"]


async def test_sandbox_without_a_backend_is_refused(
    repo: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(sandbox, "_probe", lambda name: False)
    code = await git_worker.main([str(repo), "t", "--branch", "agent/d", "--sandbox"])
    assert code == 2
    assert "bubblewrap" in capsys.readouterr().err
