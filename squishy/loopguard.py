"""Result-aware loop detection, ported from agent-loop-bench's detectors.

Small and heavily quantized models fail agentic work in a recognisable way:
they repeat a tool call, bounce between two of them, or wander over calls
they have already made. agent-loop-bench measures that from the outside;
this module watches for the same shapes from the inside, one step at a
time, so the harness can say so *in the tool result* while the model can
still act on it.

A loop is behaviour that brings in nothing new. Every detector therefore
keys on what a call returned as well as on the call itself: a retry that
finally succeeds, a test re-run after an edit, or paging through results
changes the result and is never flagged.

Kinds, mirroring agent-loop-bench (thresholds slightly tighter, because
here an early warning is cheap and a late one is a wasted turn on a CPU):

``exact_repeat``  the same call with the same result, 3 times in a row
``near_repeat``   4 calls whose arguments differ only cosmetically
                  (``cat  x`` / ``cat ./x``) and that return the same thing
``cycle``         a period-2..4 pattern repeated for 3 rounds, same results
``stagnation``    N consecutive steps that were all seen before

This module is pure: no tool plumbing and no imports from the rest of
squishy, so ``tools/base.py`` can hold a guard without an import cycle.
"""

from __future__ import annotations

import json
import re
import zlib
from dataclasses import dataclass, field

_WS = re.compile(r"\s+")
_DOT_SLASH = re.compile(r"(^|[\s=\"'])\./")
_ERRORISH = re.compile(
    r"(?i)\b(error|exception|traceback|not found|no such file|cannot|denied|"
    r"failed|invalid|refused|exit code [1-9])"
)
# Errors that say of themselves that they will pass: a held lock, a busy
# resource, a rate limit. Repeating the call is the documented fix for these,
# so the advice has to differ from "repeating will not change anything".
_TRANSIENT = re.compile(
    r"(?i)(try again|temporar|busy|lock(ed| is held)|rate.?limit|timed? ?out|"
    r"unavailable|\b503\b|\b429\b)"
)


def is_transient(text: str) -> bool:
    """True when an error message says of itself that it will pass."""
    return bool(_TRANSIENT.search(text[:2000]))


_BRIEF_KEYS = ("command", "path", "pattern", "query", "symbol", "url")


def _cosmetic(value: object) -> object:
    if not isinstance(value, str):
        return value
    return _DOT_SLASH.sub(r"\1", _WS.sub(" ", value).strip())


def normalize_args(args: dict[str, object]) -> str:
    """Arguments with cosmetic differences (whitespace, ``./``) removed."""
    return json.dumps(
        {k: _cosmetic(v) for k, v in sorted(args.items())},
        sort_keys=True,
        default=str,
    )


def _exact(args: dict[str, object]) -> str:
    return json.dumps(args, sort_keys=True, default=str)


def _result_hash(text: str) -> int:
    return zlib.crc32(_WS.sub(" ", text).strip().encode("utf-8", "replace"))


def brief_call(name: str, args: dict[str, object]) -> str:
    """``read_file(a.py)`` — enough to recognise the call, short enough to quote."""
    for key in _BRIEF_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val:
            val = _WS.sub(" ", val).strip()
            if len(val) > 60:
                val = val[:57] + "..."
            return f"{name}({val})"
    return f"{name}()"


@dataclass(frozen=True)
class _Step:
    exact: str
    near: str
    result: int
    brief: str
    failed: bool
    transient: bool = False


@dataclass(frozen=True)
class LoopFinding:
    kind: str
    count: int
    calls: tuple[str, ...]
    failed: bool
    period: int = 1
    # Every result in the loop was an error that says it is temporary.
    transient: bool = False

    def describe(self) -> str:
        """One sentence naming the loop, quoting the calls involved."""
        if self.kind == "cycle":
            chain = " → ".join(self.calls)
            return (
                f"You have repeated the same {self.period} steps ({chain}) "
                f"{self.count} times and every result was identical."
            )
        if self.kind == "stagnation":
            return (
                f"Your last {self.count} calls ({', '.join(self.calls)}) all "
                "repeated earlier calls and returned what they returned before."
            )
        what = self.calls[0] if self.calls else "this call"
        how = "nearly identical" if self.kind == "near_repeat" else "identical"
        return (
            f"{what} has now been called {self.count} times in a row with "
            f"{how} arguments and returned the same result each time."
        )


@dataclass
class LoopGuard:
    """Watches (call, result) steps and reports loops as they form."""

    repeat: int = 3
    near_repeat: int = 4
    cycle_rounds: int = 3
    max_period: int = 4
    stagnation: int = 8
    steps: list[_Step] = field(default_factory=list)
    seen: set[tuple[str, int]] = field(default_factory=set)
    # Consecutive steps that repeated an earlier (call, result) pair.
    stale_run: int = 0
    # Consecutive findings with no novel step in between: the escalation level.
    streak: int = 0
    findings: dict[str, int] = field(default_factory=dict)

    def observe(
        self,
        name: str,
        args: dict[str, object],
        result: str,
    ) -> LoopFinding | None:
        exact = f"{name}:{_exact(args)}"
        step = _Step(
            exact=exact,
            near=f"{name}:{normalize_args(args)}",
            result=_result_hash(result),
            brief=brief_call(name, args),
            failed=bool(_ERRORISH.search(result[:2000])),
            transient=is_transient(result),
        )
        self.steps.append(step)
        if len(self.steps) > 64:
            del self.steps[: len(self.steps) - 64]
        key = (exact, step.result)
        novel = key not in self.seen
        self.seen.add(key)
        self.stale_run = 0 if novel else self.stale_run + 1

        finding = self._detect()
        if finding is not None:
            self.streak += 1
            self.findings[finding.kind] = self.findings.get(finding.kind, 0) + 1
        elif novel:
            self.streak = 0
        return finding

    def reset(self) -> None:
        """Forget the run so far, e.g. when the user starts a new task."""
        self.steps.clear()
        self.seen.clear()
        self.stale_run = 0
        self.streak = 0

    # ------------------------------------------------------------------

    def _detect(self) -> LoopFinding | None:
        return self._exact_repeat() or self._near_repeat() or self._cycle() or self._stagnation()

    def _run_length(self, same) -> int:  # type: ignore[no-untyped-def]
        last = self.steps[-1]
        n = 0
        for s in reversed(self.steps):
            if not same(s, last):
                break
            n += 1
        return n

    def _exact_repeat(self) -> LoopFinding | None:
        n = self._run_length(lambda s, t: s.exact == t.exact and s.result == t.result)
        if n < self.repeat:
            return None
        last = self.steps[-1]
        return LoopFinding(
            "exact_repeat",
            n,
            (last.brief,),
            last.failed,
            transient=last.transient,
        )

    def _near_repeat(self) -> LoopFinding | None:
        n = self._run_length(lambda s, t: s.near == t.near and s.result == t.result)
        if n < self.near_repeat:
            return None
        last = self.steps[-1]
        return LoopFinding(
            "near_repeat",
            n,
            (last.brief,),
            last.failed,
            transient=last.transient,
        )

    def _cycle(self) -> LoopFinding | None:
        for p in range(2, self.max_period + 1):
            span = p * self.cycle_rounds
            if len(self.steps) < span:
                break
            tail = self.steps[-span:]
            pattern = tail[:p]
            if len({(s.exact, s.result) for s in pattern}) < 2:
                continue  # a period-1 pattern is an exact repeat, not a cycle
            if all(
                (tail[i].exact, tail[i].result) == (pattern[i % p].exact, pattern[i % p].result)
                for i in range(span)
            ):
                return LoopFinding(
                    "cycle",
                    self.cycle_rounds,
                    tuple(s.brief for s in pattern),
                    any(s.failed for s in pattern),
                    period=p,
                )
        return None

    def _stagnation(self) -> LoopFinding | None:
        if self.stale_run < self.stagnation:
            return None
        recent = self.steps[-self.stale_run :]
        briefs: list[str] = []
        for s in recent:
            if s.brief not in briefs:
                briefs.append(s.brief)
        return LoopFinding(
            "stagnation",
            self.stale_run,
            tuple(briefs[:4]),
            any(s.failed for s in recent),
        )


__all__ = ["LoopFinding", "LoopGuard", "brief_call", "normalize_args"]
