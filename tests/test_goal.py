"""`/goal`: keep working until a check passes, and stop when it cannot."""

from __future__ import annotations

from pathlib import Path

import pytest

from squishy.agent import TaskResult
from squishy.config import Config
from squishy.goal import CheckResult, Goal, check_runner, parse_goal, pursue


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("fix the tests", Goal("fix the tests")),
        ("fix it --check pytest -q", Goal("fix it", "pytest -q")),
        ('fix it --check "pytest -q"', Goal("fix it", "pytest -q")),
        ('x --check grep -q "a b" f', Goal("x", 'grep -q "a b" f')),
        ('x --check "$A" = "$B"', Goal("x", '"$A" = "$B"')),
    ],
)
def test_parse_goal(line: str, expected: Goal) -> None:
    assert parse_goal(line) == expected


@pytest.mark.parametrize("line", ["", "  ", "--check pytest", "fix --check"])
def test_parse_goal_rejects_incomplete_input(line: str) -> None:
    with pytest.raises(ValueError):
        parse_goal(line)


class _Run:
    def __init__(self, **result) -> None:
        self.prompts: list[str] = []
        self.result = TaskResult(**{"success": True, **result})

    async def __call__(self, prompt: str) -> TaskResult:
        self.prompts.append(prompt)
        return self.result


def _checks(*results: tuple[bool, str]):
    queue = [CheckResult(*r) for r in results]

    async def check(command: str) -> CheckResult:
        return queue.pop(0)

    return check


async def test_continues_with_the_check_output_until_it_passes() -> None:
    run = _Run()
    outcome = await pursue(
        Goal("fix it", "t"), run, _checks((False, "E assert 1 == 2"), (True, ""))
    )
    assert outcome.met is True and outcome.rounds == 2
    assert run.prompts[0].startswith("fix it")
    assert "E assert 1 == 2" in run.prompts[1]


async def test_stops_at_the_round_limit() -> None:
    checks = _checks((False, "a"), (False, "b"), (False, "c"))
    outcome = await pursue(Goal("g", "t", max_rounds=3), _Run(), checks)
    assert outcome.met is False and outcome.rounds == 3
    assert "3 rounds" in outcome.reason


async def test_stops_when_nothing_changes() -> None:
    checks = _checks((False, "same"), (False, "same"), (False, "same"))
    outcome = await pursue(Goal("g", "t"), _Run(), checks)
    assert outcome.met is False and outcome.rounds == 2
    assert "no progress" in outcome.reason


async def test_stops_on_a_model_error() -> None:
    run = _Run(success=False, error="LLM returned 500")
    outcome = await pursue(Goal("g", "t"), run, _checks())
    assert outcome.met is False and "LLM returned 500" in outcome.reason


async def test_without_a_check_it_runs_once_and_claims_nothing() -> None:
    run = _Run()
    outcome = await pursue(Goal("g"), run, _checks())
    assert outcome.met is None and len(run.prompts) == 1


async def test_check_runner_reports_exit_status_and_output(tmp_path: Path) -> None:
    check = check_runner(Config(working_dir=str(tmp_path)))
    assert (await check("true")).passed
    failed = await check("echo nope; exit 3")
    assert not failed.passed and "nope" in failed.output
    # Repeating one check must never be refused as a loop.
    for _ in range(6):
        assert "nope" in (await check("echo nope; exit 3")).output
