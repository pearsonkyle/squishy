"""`/goal`: pursue an objective until a shell check passes.

The check is the judge, not the model: a small model will happily report
success on a failing test. Without a check the goal is only pinned in context.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from squishy.agent import TaskResult
from squishy.config import Config
from squishy.tools.base import ToolContext
from squishy.tools.shell import run_command

_FEEDBACK_CHARS = 2000
CHECK_TIMEOUT = 600


@dataclass(frozen=True)
class Goal:
    text: str
    check: str | None = None
    max_rounds: int = 5


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    output: str = ""


@dataclass(frozen=True)
class GoalResult:
    met: bool | None  # None: there was no check to decide it
    rounds: int
    reason: str


RunAgent = Callable[[str], Awaitable[TaskResult]]
RunCheck = Callable[[str], Awaitable[CheckResult]]
OnCheck = Callable[[int, CheckResult], None]


def parse_goal(line: str) -> Goal:
    """``<objective> [--check <command>]``; raises ValueError if incomplete."""
    text, flag, check = f" {line} ".partition(" --check ")
    text, check = text.strip(), check.strip()
    if not text:
        raise ValueError("a goal needs an objective")
    if flag and not check:
        raise ValueError("--check needs a command")
    quoted = len(check) > 1 and check[0] == check[-1] and check[0] in "\"'"
    if quoted and check[0] not in check[1:-1]:
        check = check[1:-1]
    return Goal(text, check or None)


def check_runner(config: Config) -> RunCheck:
    """Run checks the way the agent runs commands, sandbox included."""

    async def run(command: str) -> CheckResult:
        # A fresh context each time: the agent's repeat counter would otherwise
        # refuse a check that keeps printing the same failure.
        ctx = ToolContext(
            working_dir=config.working_dir,
            permission_mode="yolo",
            use_sandbox=config.use_sandbox,
            sandbox_image=config.sandbox_image,
        )
        result = await run_command.run(
            {"command": command, "timeout": CHECK_TIMEOUT}, ctx
        )
        data = result.data or {}
        output = f"{data.get('stdout', '')}\n{data.get('stderr', '')}".strip()
        return CheckResult(result.success, output or result.error or "")

    return run


def _first_prompt(goal: Goal) -> str:
    if goal.check is None:
        return goal.text
    return f"{goal.text}\n\nThe goal is met when `{goal.check}` exits with status 0."


def _retry_prompt(goal: Goal, result: CheckResult) -> str:
    return (
        f"`{goal.check}` still fails, so the goal is not met. Its output:\n\n"
        f"{result.output[-_FEEDBACK_CHARS:]}\n\nKeep going: {goal.text}"
    )


async def pursue(
    goal: Goal, run_agent: RunAgent, run_check: RunCheck, on_check: OnCheck | None = None
) -> GoalResult:
    """Run rounds until the check passes, nothing changes, or the limit."""
    prompt = _first_prompt(goal)
    previous: str | None = None
    for round_no in range(1, goal.max_rounds + 1):
        task = await run_agent(prompt)
        if not task.success and "max turns" not in task.error:
            return GoalResult(False, round_no, task.error or "the run failed")
        if goal.check is None:
            return GoalResult(None, round_no, "no check given")
        result = await run_check(goal.check)
        if on_check is not None:
            on_check(round_no, result)
        if result.passed:
            return GoalResult(True, round_no, "check passed")
        if result.output == previous:
            return GoalResult(False, round_no, "no progress: the check output is unchanged")
        previous = result.output
        prompt = _retry_prompt(goal, result)
    return GoalResult(False, goal.max_rounds, f"still failing after {goal.max_rounds} rounds")
