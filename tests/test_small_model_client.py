"""Client-side tolerance for small local models.

Three things a 0.5-4B model served by llama.cpp does that a frontier API
does not: it writes a tool call as JSON text instead of a structured call,
it streams reasoning as ``reasoning_content``, and it sometimes degenerates
into repeating the same span until the token cap.
"""

from __future__ import annotations

from squishy.client import (
    _parse_json_tool_calls,
    _strip_json_tool_calls,
    strip_echoed_tool_responses,
    wire_messages,
)
from squishy.degenerate import RepetitionWatch

KNOWN = frozenset({"read_file", "run_command", "write_file"})


def test_bare_json_tool_call() -> None:
    text = '{"name": "read_file", "arguments": {"path": "a.py"}}'
    calls = _parse_json_tool_calls(text, KNOWN)
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].args == {"path": "a.py"}


def test_hermes_tool_call_tags() -> None:
    text = (
        "Let me look.\n<tool_call>\n"
        '{"name": "run_command", "arguments": {"command": "ls"}}\n</tool_call>'
    )
    calls = _parse_json_tool_calls(text, KNOWN)
    assert [c.name for c in calls] == ["run_command"]
    assert _strip_json_tool_calls(text, KNOWN) == "Let me look."


def test_fenced_json_and_parameters_key() -> None:
    text = '```json\n{"name": "read_file", "parameters": {"path": "b.py"}}\n```'
    calls = _parse_json_tool_calls(text, KNOWN)
    assert calls and calls[0].args == {"path": "b.py"}


def test_arguments_as_json_string() -> None:
    text = '{"name": "read_file", "arguments": "{\\"path\\": \\"c.py\\"}"}'
    calls = _parse_json_tool_calls(text, KNOWN)
    assert calls and calls[0].args == {"path": "c.py"}


def test_unknown_tool_name_is_left_as_prose() -> None:
    text = '{"name": "hello", "arguments": {"message": "hi"}}'
    assert _parse_json_tool_calls(text, KNOWN) == []


def test_multiple_calls() -> None:
    text = (
        '{"name": "read_file", "arguments": {"path": "a"}}\n'
        '{"name": "read_file", "arguments": {"path": "b"}}'
    )
    calls = _parse_json_tool_calls(text, KNOWN)
    assert [c.args["path"] for c in calls] == ["a", "b"]
    assert len({c.id for c in calls}) == 2


def test_prose_with_braces_is_not_a_call() -> None:
    assert _parse_json_tool_calls("use a dict like {'a': 1}", KNOWN) == []


# --- degeneration ----------------------------------------------------------


def _feed(w: RepetitionWatch, text: str, chunk: int = 7) -> bool:
    return any(w.feed(text[i:i + chunk]) for i in range(0, len(text), chunk))


def test_repeating_line_trips() -> None:
    w = RepetitionWatch()
    assert _feed(w, "Sure. " + "I will now read the file.\n" * 80)
    # The kept prefix ends where the repetition began (plus at most one copy).
    assert len(w.kept_text()) < 200


def test_ordinary_prose_does_not_trip() -> None:
    w = RepetitionWatch()
    text = " ".join(f"word{i} means something different each time" for i in range(300))
    assert not _feed(w, text)


def test_code_with_similar_lines_does_not_trip() -> None:
    w = RepetitionWatch()
    code = "\n".join(f"    x_{i} = compute({i}, y={i * 2})" for i in range(200))
    assert not _feed(w, code)


def test_short_periodic_runs_need_a_long_span() -> None:
    w = RepetitionWatch()
    # A markdown rule or a short separator line is periodic but legitimate.
    assert not _feed(w, "intro\n" + "-" * 120 + "\nmore text after the rule\n")


def test_single_char_flood_trips() -> None:
    w = RepetitionWatch()
    assert _feed(w, "ok " + "!" * 3000)


def test_private_keys_never_reach_the_endpoint() -> None:
    msgs = [
        {"role": "assistant", "content": "ledger", "_squishy_ledger": ["a"]},
        {"role": "tool", "tool_call_id": "c", "content": "x", "_squishy_anchor": True},
        {"role": "user", "content": "plain"},
    ]
    out = wire_messages(msgs)
    assert all(not k.startswith("_squishy") for m in out for k in m)
    assert msgs[0]["_squishy_ledger"] == ["a"]  # the loop's own copy is untouched
    assert out[2] is msgs[2]


def test_echoed_tool_response_is_an_empty_reply() -> None:
    assert strip_echoed_tool_responses("<tool_response>\n\n</tool_response>\n") == ""
    echoed = '<tool_response>\n{"error": "command exited 75"}\n</tool_response>'
    assert strip_echoed_tool_responses(echoed) == ""


def test_prose_around_an_echo_survives() -> None:
    text = "The check failed.\n<tool_response>{}</tool_response>"
    assert strip_echoed_tool_responses(text) == "The check failed."
    assert strip_echoed_tool_responses("plain answer") == "plain answer"
