"""Run one squishy task in a throwaway git worktree and commit it to a branch.

    python examples/git_worker.py ~/code/app "fix the failing test" \
        --branch agent/fix-test --check "pytest -q"

Your checkout is not touched. Nothing is pushed: review the branch, then push or
delete it. Exit status: 0 committed (and the check passed), 1 check failed,
2 nothing changed or bad input.

A worktree separates the files, it is NOT a sandbox: the agent runs shell
commands, and --check runs the code it wrote, with your permissions. Use
--sandbox (both run isolated, without network) or a disposable machine for
tasks or repositories you do not trust. Git hooks are skipped for the commit.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from squishy.api import Squishy
from squishy.errors import SandboxUnavailable
from squishy.sandbox import command_argv, detect_backend


class WorkerError(Exception):
    """The request cannot be carried out as given."""


class AgentResult(Protocol):
    success: bool
    final_text: str


RunAgent = Callable[[str, str], Awaitable[AgentResult]]


@dataclass(frozen=True)
class WorkerResult:
    branch: str
    committed: bool
    check_passed: bool | None
    agent_succeeded: bool
    summary: str


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)


def _git_ok(cwd: Path, *args: str) -> str:
    done = _git(cwd, *args)
    if done.returncode:
        raise WorkerError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout.strip()


def check_command(check: str, tree: Path, sandbox_image: str | None) -> list[str]:
    """The argv that runs ``check``: on this machine, or in the sandbox."""
    if sandbox_image is None:
        return ["sh", "-c", check]
    backend = detect_backend(sandbox_image)
    return command_argv(backend, check, tree, tree, sandbox_image)


def _validate(repo: Path, task: str, branch: str) -> None:
    if not task.strip():
        raise WorkerError("the task is empty")
    if not repo.is_dir() or _git(repo, "rev-parse", "--git-dir").returncode:
        raise WorkerError(f"{repo} is not a git repository")
    if branch.startswith("-") or _git(repo, "check-ref-format", "--branch", branch).returncode:
        raise WorkerError(f"{branch!r} is not a valid branch name")
    if not _git(repo, "rev-parse", "--verify", "-q", f"refs/heads/{branch}").returncode:
        raise WorkerError(f"branch {branch!r} already exists")
    if _git(repo, "var", "GIT_COMMITTER_IDENT").returncode:
        raise WorkerError("git has no identity; set user.name and user.email")


def _commit(tree: Path, branch: str, task: str, check_passed: bool | None) -> None:
    """Commit what the agent left uncommitted, without squishy's own index."""
    # The agent may have switched branches; the result belongs on ``branch``.
    _git_ok(tree, "symbolic-ref", "HEAD", f"refs/heads/{branch}")
    _git_ok(tree, "add", "-A", "--", ".", ":(exclude).squishy")
    if _git(tree, "diff", "--cached", "--quiet").returncode:
        prefix = "[check failed] " if check_passed is False else ""
        subject = " ".join(task.split())[:60]
        message = f"{prefix}squishy: {subject}"
        _git_ok(tree, "-c", "core.hooksPath=/dev/null", "commit", "-qm", message)


def _restore_link(link: Path, content: str) -> None:
    """Point the worktree back at the real repository before running git in it."""
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir():
        shutil.rmtree(link)
    link.write_text(content)


async def run_worker(
    repo: Path,
    task: str,
    *,
    branch: str,
    run_agent: RunAgent,
    check: str | None = None,
    base: str = "HEAD",
    sandbox_image: str | None = None,
) -> WorkerResult:
    """Run ``task`` on a new ``branch`` cut from ``base``; keep it only if it changed."""
    _validate(repo, task, branch)
    start = _git_ok(repo, "rev-parse", "--verify", f"{base}^{{commit}}")
    with tempfile.TemporaryDirectory(prefix="squishy-worker-") as scratch:
        tree = Path(scratch) / "tree"
        _git_ok(repo, "worktree", "add", "-q", "-b", branch, str(tree), start)
        link = tree / ".git"
        git_link = link.read_text()
        try:
            outcome = await run_agent(task, str(tree))
            _restore_link(link, git_link)
            passed: bool | None = None
            if check:
                argv = check_command(check, tree, sandbox_image)
                passed = subprocess.run(argv, cwd=tree).returncode == 0
                _restore_link(link, git_link)
            _commit(tree, branch, task, passed)
            committed = _git_ok(tree, "rev-parse", "HEAD") != start
        finally:
            _git(repo, "worktree", "remove", "--force", str(tree))
            if _git(repo, "rev-parse", "-q", "--verify", branch).stdout.strip() == start:
                _git(repo, "branch", "-D", branch)
    return WorkerResult(branch, committed, passed, outcome.success, outcome.final_text)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", type=Path)
    parser.add_argument("task")
    parser.add_argument("--branch", required=True)
    parser.add_argument("--check", help="shell command that must pass, e.g. 'pytest -q'")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--sandbox", action="store_true", help="isolate shell commands and the check")
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    # Model and endpoint come from SQUISHY_MODEL and SQUISHY_BASE_URL.
    try:
        agent = Squishy(max_turns=args.max_turns, use_sandbox=args.sandbox)
    except SandboxUnavailable as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    async with agent as squishy:

        async def run_agent(task: str, cwd: str) -> AgentResult:
            return await squishy.run(task, working_dir=cwd, timeout=args.timeout)

        try:
            result = await run_worker(
                args.repo.expanduser().resolve(),
                args.task,
                branch=args.branch,
                run_agent=run_agent,
                check=args.check,
                base=args.base,
                sandbox_image=squishy.sandbox_image if args.sandbox else None,
            )
        except WorkerError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    print(result.summary)
    if not result.committed:
        print("No changes; no branch was kept.")
        return 2
    print(f"Committed to {result.branch}. Review: git diff {args.base}...{result.branch}")
    return 1 if result.check_passed is False else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
