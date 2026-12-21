"""UX for small local models: flags, the context meter, /context, discovery."""

from __future__ import annotations

import json

import httpx

import squishy.cli as cli
from squishy.client import Client, probe_endpoints
from squishy.context import LEDGER_MARKER, context_breakdown
from squishy.display import Display, context_meter

# --- flags ------------------------------------------------------------------


def test_temperature_no_longer_swallows_the_mode_flag() -> None:
    cfg = cli._build_config(cli._parse_args(["--temperature", "0.7", "--yolo"]))
    assert cfg.temperature == 0.7
    assert cfg.permission_mode == "yolo"


def test_max_tokens_and_context_strategy_flags() -> None:
    cfg = cli._build_config(cli._parse_args(["--max-tokens", "1024", "--context", "trim"]))
    assert cfg.max_tokens == 1024
    assert cfg.context_strategy == "trim"


def test_small_preset_narrows_the_schema_and_the_reply_budget() -> None:
    cfg = cli._build_config(cli._parse_args(["--small"]))
    assert cfg.tool_profile == "minimal"
    assert cfg.max_tokens <= 4096


def test_small_preset_respects_explicit_choices() -> None:
    cfg = cli._build_config(cli._parse_args(["--small", "--tools", "shell", "--max-tokens", "512"]))
    assert cfg.tool_profile == "shell"
    assert cfg.max_tokens == 512


# --- the context view --------------------------------------------------------


def test_context_breakdown_groups_by_kind() -> None:
    msgs = [
        {"role": "system", "content": "s" * 350},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "ledger", LEDGER_MARKER: ["a"]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "x" * 3500},
    ]
    rows = dict(context_breakdown(msgs))
    assert set(rows) >= {"system prompt", "task", "step ledger", "tool output", "assistant"}
    assert rows["tool output"] > rows["system prompt"] > rows["task"]


def test_context_meter_reports_fill() -> None:
    text = context_meter(4_000, 16_000)
    assert "4.0K/16.0K" in text
    assert "25%" in text


def test_context_meter_without_a_window() -> None:
    assert context_meter(1_200, 0) == "1.2K"


def test_display_tracks_current_context_not_cumulative_tokens() -> None:
    d = Display()
    d.stats.context_window = 10_000
    d.note_context(3_000)
    d.note_context(2_500)  # after a fold the context shrinks
    assert d.stats.context_tokens == 2_500


# --- discovery --------------------------------------------------------------


async def test_llamacpp_context_window_from_props() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 16384}})
        return httpx.Response(404)

    c = Client(base_url="http://127.0.0.1:9/v1", api_key="x", model="m")
    n = await c.discover_context_window(transport=httpx.MockTransport(handler))
    assert n == 16384
    assert c.context_window == 16384


async def test_context_window_discovery_failure_is_quiet() -> None:
    c = Client(base_url="http://127.0.0.1:9/v1", api_key="x", model="m")
    n = await c.discover_context_window(
        transport=httpx.MockTransport(lambda r: httpx.Response(500)),
    )
    assert n == 0


async def test_probe_endpoints_finds_the_first_live_server() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8080 and request.url.path == "/v1/models":
            return httpx.Response(200, content=json.dumps({"data": [{"id": "m"}]}))
        raise httpx.ConnectError("refused")

    found = await probe_endpoints(
        ["http://127.0.0.1:1234/v1", "http://127.0.0.1:8080/v1"],
        transport=httpx.MockTransport(handler),
    )
    assert found == "http://127.0.0.1:8080/v1"


async def test_probe_endpoints_none_alive() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert await probe_endpoints(
        ["http://127.0.0.1:1234/v1"], transport=httpx.MockTransport(handler),
    ) is None


# --- /compact ---------------------------------------------------------------


async def test_fold_now_shrinks_history_and_leaves_a_ledger(tmp_path) -> None:
    from conftest import FakeClient

    from squishy.agent import Agent
    from squishy.config import Config

    cfg = Config(working_dir=str(tmp_path), permission_mode="yolo", save_sessions=False,
                 context_window=8_000)
    agent = Agent(cfg, FakeClient(script=[]))  # type: ignore[arg-type]
    agent.messages.append({"role": "user", "content": "task"})
    for i in range(10):
        agent.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "run_command", "arguments": json.dumps({"command": f"ls {i}"})}}]})
        agent.messages.append({"role": "tool", "tool_call_id": f"c{i}", "name": "run_command",
                               "content": json.dumps({"exit_code": 0, "stdout": "y" * 1500})})
    before, after = agent.fold_now()
    assert after < before
    assert any(m.get(LEDGER_MARKER) for m in agent.messages)


# --- streaming hold-back ------------------------------------------------------


class _Screen(Display):
    def __init__(self) -> None:
        super().__init__()
        self.shown: list[str] = []

    def streaming_text_chunk(self, s: str) -> None:
        self.shown.append(s)


async def _stream(agent, chunks, completion):
    agent._begin_stream()
    for c in chunks:
        await agent._on_text(c)
    agent._end_stream(completion)
    return "".join(agent.display.shown)


async def test_tool_call_text_is_not_streamed_to_the_screen(tmp_path) -> None:
    from conftest import FakeClient

    from squishy.agent import Agent
    from squishy.client import CompletionResult, ToolCall
    from squishy.config import Config

    agent = Agent(Config(working_dir=str(tmp_path), save_sessions=False),
                  FakeClient(script=[]), _Screen())  # type: ignore[arg-type]
    done = CompletionResult(tool_calls=[ToolCall(id="c", name="read_file", args={"path": "a"})])
    shown = await _stream(agent, ["```", "json\n{\"name\": ", "\"read_file\"}"], done)
    assert shown == ""


async def test_prose_streams_immediately(tmp_path) -> None:
    from conftest import FakeClient

    from squishy.agent import Agent
    from squishy.client import CompletionResult
    from squishy.config import Config

    agent = Agent(Config(working_dir=str(tmp_path), save_sessions=False),
                  FakeClient(script=[]), _Screen())  # type: ignore[arg-type]
    agent._begin_stream()
    await agent._on_text("Fixed ")
    assert agent.display.shown == ["Fixed "]
    await agent._on_text("the bug.")
    agent._end_stream(CompletionResult(text="Fixed the bug."))
    assert "".join(agent.display.shown) == "Fixed the bug."


async def test_held_text_that_was_prose_is_shown_at_the_end(tmp_path) -> None:
    from conftest import FakeClient

    from squishy.agent import Agent
    from squishy.client import CompletionResult
    from squishy.config import Config

    agent = Agent(Config(working_dir=str(tmp_path), save_sessions=False),
                  FakeClient(script=[]), _Screen())  # type: ignore[arg-type]
    shown = await _stream(agent, ["{not a call}"], CompletionResult(text="{not a call}"))
    assert shown == "{not a call}"
