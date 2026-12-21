"""Loop steering in the agent loop: notice, temperature, stop.

Every correction here rides on the tool result (the loop's load-bearing
rule), except the cut-off notice after a degenerate reply, which has no tool
call to attach to.
"""

from __future__ import annotations

from conftest import FakeClient

from squishy.agent import Agent
from squishy.client import CompletionResult, ToolCall
from squishy.config import Config


def _cfg(tmp_path, **kw) -> Config:
    cfg = Config()
    cfg.working_dir = str(tmp_path)
    cfg.permission_mode = "yolo"
    cfg.max_turns = 30
    cfg.save_sessions = False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _cycle_script(n: int) -> list[CompletionResult]:
    script = []
    for i in range(n):
        cmd = "cat a.txt" if i % 2 == 0 else "cat b.txt"
        script.append(CompletionResult(
            tool_calls=[ToolCall(id=f"c{i}", name="run_command", args={"command": cmd})],
        ))
    return script


def _tool_texts(agent: Agent) -> list[str]:
    return [str(m.get("content", "")) for m in agent.messages if m.get("role") == "tool"]


async def test_cycle_gets_a_loop_notice_in_the_tool_result(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n")
    (tmp_path / "b.txt").write_text("beta\n")
    fake = FakeClient(script=_cycle_script(8))
    agent = Agent(_cfg(tmp_path), fake)  # type: ignore[arg-type]
    result = await agent.run("look at the files")
    notices = [t for t in _tool_texts(agent) if "[loop]" in t]
    assert notices, _tool_texts(agent)
    assert "cat a.txt" in notices[0] and "cat b.txt" in notices[0]
    # No out-of-band user message was injected for it.
    users = [m for m in result.messages if m.get("role") == "user"]
    assert len(users) == 1


async def test_loop_raises_temperature_for_the_next_turns(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n")
    (tmp_path / "b.txt").write_text("beta\n")
    fake = FakeClient(script=_cycle_script(8))
    agent = Agent(_cfg(tmp_path, temperature=0.3), fake)  # type: ignore[arg-type]
    agent.client.temperature = 0.3  # type: ignore[attr-defined]
    await agent.run("look at the files")
    assert fake.temperatures[0] is None
    boosted = [t for t in fake.temperatures if t is not None]
    assert boosted and all(abs(t - 0.7) < 1e-9 for t in boosted)


async def test_run_stops_when_the_model_never_leaves_the_loop(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n")
    fake = FakeClient(script=[
        CompletionResult(tool_calls=[
            ToolCall(id=f"c{i}", name="read_file", args={"path": "nope.txt"}),
        ])
        for i in range(30)
    ])
    agent = Agent(_cfg(tmp_path, loop_abort_streak=3), fake)  # type: ignore[arg-type]
    result = await agent.run("read nope.txt")
    assert not result.success
    assert "loop" in result.error
    assert result.turns_used < 10


async def test_novel_steps_are_never_warned(tmp_path) -> None:
    for i in range(6):
        (tmp_path / f"f{i}.txt").write_text(f"file {i}\n")
    fake = FakeClient(script=[
        CompletionResult(tool_calls=[
            ToolCall(id=f"c{i}", name="read_file", args={"path": f"f{i}.txt"}),
        ])
        for i in range(6)
    ])
    agent = Agent(_cfg(tmp_path), fake)  # type: ignore[arg-type]
    await agent.run("read every file")
    assert not any("[loop]" in t for t in _tool_texts(agent))
    assert all(t is None for t in fake.temperatures)


async def test_degenerate_reply_is_cut_and_the_run_continues(tmp_path) -> None:
    fake = FakeClient(script=[
        CompletionResult(text="I will check. I will check.", finish_reason="repetition"),
        CompletionResult(text="All done."),
    ])
    agent = Agent(_cfg(tmp_path), fake)  # type: ignore[arg-type]
    result = await agent.run("do the thing")
    assert result.success
    assert result.final_text == "All done."
    sent = fake.calls_seen[1]
    assert any("cut off" in str(m.get("content", "")) for m in sent)
    # The next request samples hotter, to get out of the rut.
    assert fake.temperatures[1] is not None
