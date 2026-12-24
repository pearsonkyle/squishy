"""REPL niceties: completion, loading servers, visible compaction."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pytest
from conftest import FakeClient
from prompt_toolkit.document import Document
from rich.console import Console

from squishy.agent import Agent
from squishy.cli import _parse_args
from squishy.client import Client, CompletionResult
from squishy.config import Config
from squishy.context import LEDGER_MARKER
from squishy.display import Display
from squishy.repl_input import SquishyCompleter


def _complete(text: str, root: Path) -> list[str]:
    completer = SquishyCompleter(str(root))
    return [c.text for c in completer.get_completions(Document(text), None)]


def test_slash_commands_complete(tmp_path: Path) -> None:
    assert _complete("/co", tmp_path) == ["/context", "/compact"]
    assert "/goal" in _complete("/", tmp_path)
    assert _complete("fix the /co", tmp_path) == []


def test_file_mentions_complete(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("")
    (tmp_path / "pkg").mkdir()
    (tmp_path / ".hidden").write_text("")
    assert _complete("read @ca", tmp_path) == ["calc.py"]
    assert _complete("read @", tmp_path) == ["calc.py", "pkg/"]
    assert _complete("read @/etc/pass", tmp_path) == []


async def test_waits_while_the_server_is_loading() -> None:
    replies = [503, 503, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        code = replies.pop(0)
        return httpx.Response(code, text="Loading model" if code == 503 else "ok")

    client = Client(base_url="http://x/v1", api_key="k", model="m")
    seen: list[int] = []
    await client.wait_until_loaded(
        transport=httpx.MockTransport(handler), interval=0, on_wait=lambda: seen.append(1)
    )
    assert replies == [] and len(seen) == 1
    await client.aclose()


async def test_an_ordinary_503_is_not_waited_on() -> None:
    client = Client(base_url="http://x/v1", api_key="k", model="m")
    transport = httpx.MockTransport(lambda r: httpx.Response(503, text="overloaded"))
    await client.wait_until_loaded(transport=transport, interval=0)
    await client.aclose()


def _display() -> Display:
    display = Display()
    display.console = Console(file=io.StringIO(), width=120, force_terminal=False)
    return display


async def test_history_is_folded_before_a_summary_is_paid_for(tmp_path: Path) -> None:
    client = FakeClient([CompletionResult(text="done.", tool_calls=[])])
    cfg = Config(working_dir=str(tmp_path), context_window=4000, save_sessions=False)
    display = _display()
    agent = Agent(cfg, client, display)
    for i in range(12):
        agent.messages += [
            {"role": "user", "content": f"step {i}"},
            {"role": "assistant", "content": "word " * 240},
        ]
    await agent.run("next")
    assert len(client.calls_seen) == 1, "a model summary was requested"
    assert any(m.get(LEDGER_MARKER) for m in agent.messages)
    assert "context folded" in display.console.file.getvalue()


def test_context_usage_counts_tool_definitions(tmp_path: Path) -> None:
    agent = Agent(
        Config(working_dir=str(tmp_path), save_sessions=False), FakeClient([]), None
    )
    rows = dict(agent.context_rows())
    assert rows["tool definitions"] > 300 and rows["system prompt"] > 0


def test_status_describes_the_session(tmp_path: Path) -> None:
    display = _display()
    display.status("edits", model="m1", goal="ship it", sandbox=False)
    out = display.console.file.getvalue()
    assert "m1" in out and "ship it" in out and "run_command asks first" in out
    assert "plan" not in out.lower().replace("repo_map", "")


async def test_compaction_thresholds_include_tool_definitions(tmp_path: Path) -> None:
    client = FakeClient([CompletionResult(text="done.", tool_calls=[])])
    cfg = Config(working_dir=str(tmp_path), context_window=8000, save_sessions=False)
    agent = Agent(cfg, client, None)
    for i in range(8):
        agent.messages += [
            {"role": "user", "content": f"step {i}"},
            {"role": "assistant", "content": "word " * 370},
        ]
    used = dict(agent.context_rows())
    total, tools = sum(used.values()), used["tool definitions"]
    assert total - tools < 8000 * cfg.fold_high < total, "setup: only tools tip it over"
    await agent.run("next")
    assert any(m.get(LEDGER_MARKER) for m in agent.messages)


async def test_the_server_token_count_brings_folding_forward(tmp_path: Path) -> None:
    client = FakeClient(
        [CompletionResult(text="ok", usage={"prompt_tokens": 5600})]
    )
    cfg = Config(working_dir=str(tmp_path), context_window=8000, save_sessions=False)
    agent = Agent(cfg, client, None)
    for i in range(8):
        agent.messages += [
            {"role": "user", "content": f"step {i}"},
            {"role": "assistant", "content": "word " * 220},
        ]
    await agent.run("first")
    assert not any(m.get(LEDGER_MARKER) for m in agent.messages)
    await agent.run("second")
    assert any(m.get(LEDGER_MARKER) for m in agent.messages)


@pytest.mark.parametrize(
    "argv", [["--check", "true"], ["--goal", "g", "-m", "hi"], ["--goal", " "]]
)
def test_goal_flags_that_make_no_sense_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        _parse_args(argv)
