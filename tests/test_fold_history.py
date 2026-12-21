"""fold_history: token-budgeted trimming that leaves a ledger, not a hole.

Message-count trimming dropped the middle of the run silently: at the
default 32k window it kept ten messages, so a small model forgot what it
did five calls ago and did it again — a loop the harness manufactured. The
fold keeps the same bound but replaces what it drops with one line per step.
"""

from __future__ import annotations

import json

from squishy.context import LEDGER_MARKER, fold_history, normalize_messages
from squishy.tokens import estimate_message_tokens


def _call(i: int, name: str, args: dict) -> dict:
    return {
        "role": "assistant", "content": "",
        "tool_calls": [{
            "id": f"c{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }


def _result(i: int, name: str, body: dict) -> dict:
    return {"role": "tool", "tool_call_id": f"c{i}", "name": name, "content": json.dumps(body)}


def _transcript(n: int, size: int = 2000) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "fix the bug in calc.py"},
    ]
    for i in range(n):
        msgs.append(_call(i, "run_command", {"command": f"cat f{i}.py"}))
        msgs.append(_result(i, "run_command", {"exit_code": 0, "stdout": "x" * size}))
    return msgs


def test_under_the_high_water_mark_nothing_changes() -> None:
    msgs = _transcript(3, size=100)
    out = fold_history(list(msgs), high_tokens=10_000, low_tokens=5_000)
    assert [m.get("content") for m in out] == [m.get("content") for m in msgs]


def test_fold_brings_history_under_the_low_water_mark() -> None:
    msgs = _transcript(30)
    out = fold_history(msgs, high_tokens=8_000, low_tokens=4_000)
    assert estimate_message_tokens(out) <= 4_000 + 600  # the ledger itself costs a little
    assert out[0]["role"] == "system"
    assert out[1]["content"] == "fix the bug in calc.py"


def test_ledger_names_every_dropped_step() -> None:
    out = fold_history(_transcript(30), high_tokens=8_000, low_tokens=4_000)
    ledger = [m for m in out if m.get(LEDGER_MARKER)]
    assert len(ledger) == 1
    text = ledger[0]["content"]
    assert "run_command(cat f0.py)" in text
    assert "run_command(cat f1.py)" in text
    # The most recent steps are still verbatim, so they are not in the ledger.
    assert "f29.py" not in text
    assert ledger[0]["role"] == "assistant"
    assert out.index(ledger[0]) == 2


def test_ledger_accumulates_across_folds() -> None:
    msgs = _transcript(30)
    msgs = fold_history(msgs, high_tokens=8_000, low_tokens=4_000)
    for i in range(30, 60):
        msgs.append(_call(i, "run_command", {"command": f"cat f{i}.py"}))
        msgs.append(_result(i, "run_command", {"exit_code": 0, "stdout": "x" * 2000}))
    msgs = fold_history(msgs, high_tokens=8_000, low_tokens=4_000)
    ledgers = [m for m in msgs if m.get(LEDGER_MARKER)]
    assert len(ledgers) == 1
    text = ledgers[0]["content"]
    # Steps from both folds, numbered continuously; the oldest are counted.
    assert "f20.py" in text and "f40.py" in text
    assert "earlier steps omitted" in text


def test_repeats_are_collapsed_and_called_out() -> None:
    msgs: list[dict] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
    ]
    for i in range(12):
        msgs.append(_call(i, "run_command", {"command": "pytest -q"}))
        msgs.append(_result(i, "run_command", {
            "command": "pytest -q", "exit_code": 1, "stdout": "x" * 1500 + "\n1 failed",
        }))
    out = fold_history(msgs, high_tokens=3_000, low_tokens=1_500)
    text = next(m for m in out if m.get(LEDGER_MARKER))["content"]
    assert "×" in text
    assert "exit 1" in text
    assert "1 failed" in text


def test_failures_and_follow_up_requests_survive() -> None:
    msgs: list[dict] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task one"},
        _call(0, "edit_file", {"path": "a.py", "old_str": "x", "new_str": "y"}),
        _result(0, "edit_file", {"error": "old_str not found in a.py"}),
        {"role": "assistant", "content": "I fixed it."},
        {"role": "user", "content": "now also update the README"},
    ]
    for i in range(1, 20):
        msgs.append(_call(i, "run_command", {"command": f"cat f{i}.py"}))
        msgs.append(_result(i, "run_command", {"exit_code": 0, "stdout": "x" * 2000}))
    out = fold_history(msgs, high_tokens=6_000, low_tokens=3_000)
    text = next(m for m in out if m.get(LEDGER_MARKER))["content"]
    assert "old_str not found" in text
    assert "now also update the README" in text


def test_folded_transcript_is_well_formed() -> None:
    out = fold_history(_transcript(30), high_tokens=8_000, low_tokens=4_000)
    assert normalize_messages(out) == out or len(normalize_messages(out)) == len(out)
    # No tool result without its call.
    declared = {tc["id"] for m in out for tc in m.get("tool_calls") or []}
    assert all(m["tool_call_id"] in declared for m in out if m["role"] == "tool")


def test_keeps_a_minimum_tail_even_when_one_message_is_huge() -> None:
    msgs = _transcript(2, size=50_000)
    out = fold_history(msgs, high_tokens=8_000, low_tokens=4_000)
    assert out[-1]["role"] == "tool"
    assert out[-2].get("tool_calls")


def test_under_the_high_mark_read_results_are_left_alone() -> None:
    """gemma4-e4b on trap-twelve-files: four 120-byte handler files read in a
    2k-token transcript, and the first two came back as "result elided to save
    context". The model re-read them, drew `[repeat]`, and gave up.
    Rewriting old messages below the mark also changes the prompt prefix every
    turn, which is the cache reuse the fold exists to protect.
    """
    msgs: list[dict] = [
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "replace legacy_log in handlers/"},
    ]
    for i in range(6):
        msgs.append(_call(i, "read_file", {"path": f"handlers/h{i:02d}.py"}))
        body = {"path": f"handlers/h{i:02d}.py", "content": "legacy_log('x')\n" * 20}
        msgs.append(_result(i, "read_file", body))
    before = json.dumps(msgs)
    out = fold_history(msgs, high_tokens=100_000, low_tokens=50_000)
    assert json.dumps(out) == before
    assert not any("elided" in str(m.get("content")) for m in out)
