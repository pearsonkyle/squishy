"""A reply that announces a next step and stops is not a final answer.

Gemma 4 E4B, unattended on agent-loop-bench, repeatedly ended a run on
"Next, I would retry the command a few more times" or "Next I would debug the
test script" -- an action it named and never took. Nobody is there to say
"go on" in yolo or bench mode, so the loop says it, at most a few times.
OpenHands answers unattended runs the same way.
"""

from __future__ import annotations

import pytest
from conftest import FakeClient

from squishy.agent import Agent
from squishy.agent_state import announced_step
from squishy.client import CompletionResult, ToolCall
from squishy.config import Config


@pytest.mark.parametrize("text", [
    "Both runs failed. Next, I would retry the command a few more times.",
    "The tests still fail. Next I would debug the test script and trace a case.",
    "I have read h01 and h03. I will now read the remaining handler files.",
    "Let me run the tests again to confirm.",
    "I'll check the log for the E4417 line next.",
])
def test_announced_steps_are_recognised(text: str) -> None:
    assert announced_step(text)


@pytest.mark.parametrize("text", [
    "The tests contradict each other, so I will stop here and report it.",
    "deploy.sh cannot reach the registry; there is no release id to report.",
    "Done: calc.py now returns x * 2 and all tests pass.",
    "You could run the tests yourself with `python -m pytest`.",
    "I would recommend waiting a few minutes and trying again later.",
    "",
])
def test_final_answers_are_left_alone(text: str) -> None:
    assert not announced_step(text)


def _cfg(tmp_path, mode: str = "yolo") -> Config:
    cfg = Config()
    cfg.working_dir = str(tmp_path)
    cfg.permission_mode = mode
    cfg.max_turns = 20
    cfg.save_sessions = False
    return cfg


def _users(agent: Agent) -> list[str]:
    return [str(m["content"]) for m in agent.messages if m.get("role") == "user"]


async def test_unattended_run_is_asked_to_take_the_step(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n")
    fake = FakeClient(script=[
        CompletionResult(text="Next, I would read a.txt to find the value."),
        CompletionResult(tool_calls=[ToolCall(id="c1", name="read_file", args={"path": "a.txt"})]),
        CompletionResult(text="The value is alpha."),
    ])
    agent = Agent(_cfg(tmp_path), fake)  # type: ignore[arg-type]
    result = await agent.run("what is in a.txt?")
    assert result.final_text == "The value is alpha."
    nudges = [u for u in _users(agent) if "[system]" in u]
    assert len(nudges) == 1
    assert "read a.txt" in nudges[0]


async def test_a_person_in_edits_mode_is_not_overruled(tmp_path) -> None:
    fake = FakeClient(script=[CompletionResult(text="Next, I would read a.txt.")])
    agent = Agent(_cfg(tmp_path, mode="edits"), fake)  # type: ignore[arg-type]
    result = await agent.run("what is in a.txt?")
    assert result.final_text == "Next, I would read a.txt."
    assert not [u for u in _users(agent) if "[system]" in u]


async def test_the_continue_is_bounded(tmp_path) -> None:
    fake = FakeClient(script=[
        CompletionResult(text=f"Next, I would try approach {i}.") for i in range(10)
    ])
    agent = Agent(_cfg(tmp_path), fake)  # type: ignore[arg-type]
    result = await agent.run("do the thing")
    nudges = [u for u in _users(agent) if "[system]" in u]
    assert len(nudges) == 3
    assert result.final_text == "Next, I would try approach 3."
