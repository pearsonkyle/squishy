"""The loop guard: result-aware loop detection, ported from agent-loop-bench.

A loop is behaviour that brings in nothing new, so every detector looks at
what a call *returned* as well as at the call. Repeating a call whose result
changes (a retry that finally succeeds, a test re-run after an edit, paging)
must never be flagged.
"""

from __future__ import annotations

from squishy.loopguard import LoopGuard, normalize_args


def _feed(g: LoopGuard, steps: list[tuple[str, dict, str]]):
    out = None
    for name, args, result in steps:
        out = g.observe(name, args, result)
    return out


def test_novel_steps_never_flag() -> None:
    g = LoopGuard()
    for i in range(20):
        assert g.observe("read_file", {"path": f"f{i}.py"}, f"body {i}") is None
    assert g.streak == 0


def test_exact_repeat_same_result_flags_on_third() -> None:
    g = LoopGuard()
    step = ("run_command", {"command": "pytest -q"}, "1 failed")
    assert _feed(g, [step, step]) is None
    f = g.observe(*step)
    assert f is not None and f.kind == "exact_repeat"
    assert f.count == 3
    assert "run_command" in f.describe()


def test_repeat_with_changing_result_is_not_a_loop() -> None:
    g = LoopGuard()
    for i in range(6):
        assert g.observe("run_command", {"command": "pytest -q"}, f"{i} failed") is None


def test_retry_that_succeeds_is_not_a_loop() -> None:
    g = LoopGuard()
    busy = ("run_command", {"command": "make"}, "resource busy")
    assert _feed(g, [busy, busy]) is None
    assert g.observe("run_command", {"command": "make"}, "ok") is None


def test_two_step_cycle() -> None:
    g = LoopGuard()
    a = ("read_file", {"path": "a.py"}, "A")
    b = ("run_command", {"command": "python a.py"}, "Traceback: boom")
    found = _feed(g, [a, b, a, b, a, b])
    assert found is not None and found.kind == "cycle"
    assert found.period == 2
    text = found.describe()
    assert "read_file" in text and "run_command" in text


def test_near_repeat_cosmetic_arg_changes() -> None:
    g = LoopGuard()
    steps = [
        ("run_command", {"command": "cat  x.txt"}, "no such file"),
        ("run_command", {"command": "cat ./x.txt"}, "no such file"),
        ("run_command", {"command": "cat x.txt "}, "no such file"),
        ("run_command", {"command": "cat x.txt"}, "no such file"),
    ]
    found = _feed(g, steps)
    assert found is not None
    assert found.kind in {"near_repeat", "exact_repeat"}


def test_stagnation_irregular_wandering() -> None:
    g = LoopGuard(stagnation=6)
    pool = [
        ("read_file", {"path": "a.py"}, "A"),
        ("read_file", {"path": "b.py"}, "B"),
        ("grep", {"pattern": "x"}, "hits"),
        ("list_dir", {"path": "."}, "a.py b.py"),
    ]
    for s in pool:
        assert g.observe(*s) is None
    order = [0, 2, 1, 3, 0, 1, 3, 2]
    findings = [g.observe(*pool[i]) for i in order]
    assert any(f is not None for f in findings)


def test_streak_resets_on_novel_step() -> None:
    g = LoopGuard()
    step = ("read_file", {"path": "a.py"}, "A")
    _feed(g, [step] * 4)
    assert g.streak >= 1
    g.observe("edit_file", {"path": "a.py", "old_str": "x", "new_str": "y"}, "ok")
    assert g.streak == 0


def test_streak_counts_consecutive_findings() -> None:
    g = LoopGuard()
    step = ("read_file", {"path": "a.py"}, "A")
    _feed(g, [step] * 6)
    assert g.streak == 4  # flagged on the 3rd, 4th, 5th and 6th


def test_normalize_args_is_cosmetic_only() -> None:
    assert normalize_args({"command": "cat  ./x"}) == normalize_args({"command": "cat x"})
    assert normalize_args({"path": "a.py"}) != normalize_args({"path": "b.py"})


def test_findings_are_counted_by_kind() -> None:
    g = LoopGuard()
    step = ("read_file", {"path": "a.py"}, "A")
    _feed(g, [step] * 4)
    assert g.findings.get("exact_repeat", 0) == 2


def test_transient_errors_are_marked() -> None:
    g = LoopGuard()
    step = ("run_command", {"command": "./check.sh"},
            "error: lock is held by another process, try again in a moment")
    f = _feed(g, [step] * 3)
    assert f is not None and f.transient
    g2 = LoopGuard()
    f2 = _feed(g2, [("run_command", {"command": "x"}, "error: no such file")] * 3)
    assert f2 is not None and not f2.transient
