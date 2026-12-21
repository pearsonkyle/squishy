"""Edit pressure, delivered in the tool result.

Two failure modes, both measured on SWE-rebench, both invisible to the model
without help:

* **The clock.** Nothing tells a model its turn budget is running out, so it
  spends a bounded budget the way it would spend an unbounded one.
  qiskit-terra-5662 wrote sixteen reproduction scripts and hit the 50-turn cap
  having never touched a source file — a run scored zero for want of one
  sentence.
* **Investigation that never converges.** cfn-lint-3965 spent 37 of its 48
  calls on `python -c` probes into one schema manager, each a small variation
  of the last. No two were identical, so the repeat detectors could not see
  it; only the run of them with nothing edited gives it away.

Both notices ride on the tool result rather than an injected `[system]` user
turn. That is the load-bearing rule of this loop (see `agent_safety`): a tool
result is causally paired with the call that produced it, is what the model is
trained to read, and cannot desynchronize the transcript.

`run_command` is deliberately not counted as a repeat by the probe brake's
sibling in `shell.py`, and re-running a reproduction *after* an edit is the
correct move — which is why the probe counter resets on every source edit
rather than counting commands for the whole run.
"""

from __future__ import annotations

import json
import re

from squishy.loopguard import LoopFinding, is_transient
from squishy.tools.base import ToolContext, ToolResult

# Consecutive commands with nothing edited before the harness says so. Eight
# is roughly where cfn-lint-3965's probe chain stopped producing new
# information and started restating the same query.
PROBE_LIMIT = 8

_EDIT_TOOLS = frozenset({"edit_file", "write_file", "undo_edit"})

# `run_command` is exempt: re-running a test after an edit is correct, and
# `shell.py` already answers a genuinely echoing command with its output-hash
# counter. Everything else repeating byte-for-byte is a loop.
_REPEAT_EXEMPT = frozenset({"run_command"})
_REPEAT_AT = 2

_REPEAT = (
    "[repeat] This is identical call #{n} — same tool, same arguments. The "
    "result above is the same as last time and will not change. Take a "
    "different step: a different query, a different range, or the edit itself."
)

_REPEAT_FAILED = (
    "[repeat] This is identical call #{n}, and it failed the same way last "
    "time. Repeating it cannot succeed. Read the exact current text with "
    "read_file(offset/limit) and copy it verbatim, or edit a different anchor."
)


def _signature(name: str, args: dict[str, object]) -> str:
    """A stable key for "the same call again", cheap to compute.

    Argument *values* matter: `read_file` on two different paths is two
    different calls, while the same path twice is the loop this catches.
    """
    parts = [f"{k}={str(v)[:200]}" for k, v in sorted(args.items())]
    return f"{name}({','.join(parts)})"

_PROBES = (
    "[probes] {n} commands run and no source file changed yet. Experiments "
    "are not converging on their own — make the edit your evidence already "
    "supports, then re-run this command to check it."
)

_BUDGET_HALF = (
    "[budget] Turn {used} of {budget}, {left} left, and no source file has "
    "been edited yet. Stop investigating and change the code you already have "
    "evidence for — you can keep testing afterwards."
)

_BUDGET_LATE = (
    "[budget] Turn {used} of {budget}, {left} left, and no source file has "
    "been edited. Make the edit on your next call, using the best explanation "
    "you have. An unedited run scores zero; a partial fix does not."
)


# Result fields that change on every call without meaning anything new (and
# the harness's own commentary, e.g. the shell echo counter's note). Left
# in, they make two identical outcomes hash differently and hide the loop.
_VOLATILE_KEY = re.compile(r"(?i)^(note|hint|warning)$|duration|elapsed|_ms$|timing|echo|hits")

# From this many consecutive findings on, the notice gives explicit permission
# to stop. agent-loop-bench's traps include tasks whose right answer is "this
# cannot be done here", and a small model will not stop unless told it may.
_LOOP_STOP_AT = 3


def _outcome_text(result: ToolResult) -> str:
    data = {
        k: v for k, v in (result.data or {}).items() if not _VOLATILE_KEY.search(str(k))
    }
    return json.dumps(data, sort_keys=True, default=str)[:20_000] + "|" + result.error


def loop_note(finding: LoopFinding, level: int) -> str:
    """The `[loop]` notice: name the loop, then say what to do instead."""
    if finding.transient:
        text = (
            f"[loop] {finding.describe()} This error says it is temporary, so "
            "one or two more tries are reasonable. If it keeps failing, report "
            "it rather than changing code to get around it."
        )
        if level >= _LOOP_STOP_AT:
            text += f" (loop warning #{level}) Stop retrying and report the error."
        return text
    if finding.failed:
        hint = (
            "The same error keeps coming back. Change the command or the code "
            "that causes it, or check the assumption behind it (does that "
            "file, function or command actually exist?)."
        )
    else:
        hint = (
            "You already have this output — use it. Make the change it points "
            "to, or move on to a different file or command."
        )
    text = f"[loop] {finding.describe()} Repeating it will not change anything. {hint}"
    if level >= _LOOP_STOP_AT:
        text += (
            f" (loop warning #{level}) If you cannot make progress, stop calling "
            "tools and reply in plain text with what you found and what is "
            "blocking you."
        )
    return text


# A held lock or a rate limit says "try again" and means it. The loop guard
# only speaks at the third repeat, and gemma4-e4b gave up after the second
# identical failure on trap-flaky-check with nothing to say a retry was the
# fix. Once the guard fires, its own transient branch takes over.
RETRY_NOTE = (
    "[retry] This error says it is temporary. Run the same command again; "
    "this kind of error often takes three or four tries to clear. Do not "
    "give up or work around it yet."
)


def record_outcome(ctx: ToolContext, name: str, result: ToolResult) -> None:
    """Update the edit/probe counters from one completed tool call.

    Only a repo file counts as an edit. A reproduction script under /tmp is
    the right move and deliberately never reaches the diff, so treating it as
    "the edit landed" would switch the pressure off at exactly the moment it
    is needed.
    """
    if name in _EDIT_TOOLS:
        if result.success and not result.data.get("scratch"):
            ctx.source_edited = True
            ctx.probe_commands = 0
        return
    if name == "run_command":
        ctx.probe_commands += 1


def budget_notice(used: int, budget: int) -> str:
    """What to say to an agent running out of turns without having edited.

    Silent below half the budget: pressure applied too early is just noise
    the model learns to skip, and the first half of a run is when exploring
    is the correct thing to be doing. Half is a reminder; four fifths is an
    instruction.
    """
    if budget <= 0 or used <= 0 or used < budget // 2:
        return ""
    left = max(0, budget - used)
    template = _BUDGET_LATE if used >= budget * 4 // 5 else _BUDGET_HALF
    return template.format(used=used, budget=budget, left=left)


def repeat_note(
    ctx: ToolContext, name: str, args: dict[str, object], failed: bool
) -> str:
    """"You have already made this exact call" — advice, never a refusal.

    The reference agent had this and squishy did not, and it shows: on
    qiskit-terra-5662 the model issued the same non-matching `edit_file` twice
    in consecutive turns and nothing told it the second one could not work.
    `read_file`'s span cache does refuse repeats, but it deliberately forgets
    after trimming, so a long run loses the signal exactly when it is needed.
    This counter never forgets, because advice cannot punish a legitimate
    re-read the way a refusal can.
    """
    if name in _REPEAT_EXEMPT:
        return ""
    key = _signature(name, args)
    count = ctx.call_signatures.get(key, 0) + 1
    ctx.call_signatures[key] = count
    if count < _REPEAT_AT:
        return ""
    return (_REPEAT_FAILED if failed else _REPEAT).format(n=count)


def pressure_note(ctx: ToolContext) -> tuple[str, list[str]]:
    """``(text, tags)`` — the notices this call earned, and their names.

    The tags are what makes the brakes measurable: they ride out through the
    tool event into the bench result, so "the model was warned and ignored it"
    and "the warning never fired" stop looking identical from the outside.
    """
    if ctx.source_edited:
        return "", []
    parts: list[str] = []
    tags: list[str] = []
    if ctx.probe_commands >= PROBE_LIMIT:
        parts.append(_PROBES.format(n=ctx.probe_commands))
        tags.append("probes")
    budget = budget_notice(ctx.turns_used, ctx.turn_budget)
    if budget:
        parts.append(budget)
        tags.append("budget")
    return "\n".join(parts), tags


def apply(
    ctx: ToolContext,
    name: str,
    result: ToolResult,
    args: dict[str, object] | None = None,
) -> ToolResult:
    """Record the call's outcome and attach any notices it earned."""
    record_outcome(ctx, name, result)
    parts: list[str] = []
    tags: list[str] = []
    finding = ctx.loop_guard.observe(name, args or {}, _outcome_text(result))
    repeat = repeat_note(ctx, name, args or {}, failed=not result.success)
    if finding is not None:
        # The loop notice names the same calls with more context; saying both
        # would spend tokens repeating ourselves at a model that is looping.
        ctx.last_loop_note = loop_note(finding, ctx.loop_guard.streak)
        parts.append(ctx.last_loop_note)
        tags.append("loop")
    elif not result.success and is_transient(result.error):
        parts.append(RETRY_NOTE)
        tags.append("retry")
    elif repeat:
        parts.append(repeat)
        tags.append("repeat")
    edit_note, edit_tags = pressure_note(ctx)
    if edit_note:
        parts.append(edit_note)
        tags.extend(edit_tags)
    ctx.last_pressure = tags
    if not parts:
        return result
    for tag in tags:
        ctx.pressure_notices[tag] = ctx.pressure_notices.get(tag, 0) + 1
    # Outside the JSON payload, not inside it. See `ToolResult.notice`.
    result.notice = "\n\n".join(parts)
    return result


__all__ = [
    "PROBE_LIMIT", "RETRY_NOTE", "apply", "budget_notice", "loop_note", "pressure_note",
    "record_outcome", "repeat_note",
]
