"""Finding code by what it does, and spending few tokens saying who uses it."""

from __future__ import annotations

from pathlib import Path

from squishy.graph import build_repo_graph
from squishy.graph.models import EdgeKind
from squishy.graph.query import explore


def _write(root: Path, rel: str, body: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def test_a_description_finds_the_symbol_through_its_module_docstring(tmp_path) -> None:
    _write(
        tmp_path,
        "pkg/degenerate.py",
        '"""Catch a streamed reply that has degenerated into repeating itself."""\n'
        "class RepetitionWatch:\n    def feed(self, chunk):\n        return False\n",
    )
    _write(tmp_path, "pkg/other.py", "def unrelated():\n    return 1\n")
    graph = build_repo_graph(tmp_path)
    out = explore(graph, tmp_path, "which class catches a stream repeating itself")
    assert "class RepetitionWatch" in out
    assert "unrelated" not in out


def test_word_forms_match(tmp_path) -> None:
    _write(
        tmp_path,
        "a.py",
        'def is_transient(msg):\n    """A temporary error that is worth retrying."""\n'
        "    return True\n",
    )
    out = explore(build_repo_graph(tmp_path), tmp_path, "retry temporary errors")
    assert "def is_transient" in out


def test_a_name_hit_still_wins_over_text(tmp_path) -> None:
    _write(
        tmp_path,
        "a.py",
        'def load():\n    return 1\n\ndef other():\n    """load load load"""\n',
    )
    out = explore(build_repo_graph(tmp_path), tmp_path, "load")
    assert "def load" in out and "def other" not in out


def test_nonsense_still_reports_no_match(tmp_path) -> None:
    _write(tmp_path, "a.py", "def load():\n    return 1\n")
    out = explore(build_repo_graph(tmp_path), tmp_path, "zzqx flurble")
    assert "No symbols match" in out


def test_production_callers_come_first_and_tests_are_counted(tmp_path) -> None:
    _write(tmp_path, "pkg/core.py", "def target():\n    return 1\n")
    _write(
        tmp_path,
        "pkg/app.py",
        "from pkg.core import target\ndef run():\n    return target()\n",
    )
    tests = "from pkg.core import target\n" + "".join(
        f"def test_{i}():\n    target()\n" for i in range(12)
    )
    _write(tmp_path, "tests/test_core.py", tests)
    out = explore(build_repo_graph(tmp_path), tmp_path, "target")
    called = next(line for line in out.splitlines() if line.startswith("Called by:"))
    assert "pkg/app.py::run" in called
    assert "12 in tests" in called
    assert "test_3" not in out


def test_relative_imports_create_edges(tmp_path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/core.py", "def helper():\n    return 1\n")
    _write(tmp_path, "pkg/sub/__init__.py", "")
    _write(tmp_path, "pkg/sub/a.py", "from ..core import helper\n")
    _write(tmp_path, "pkg/b.py", "from .core import helper\n")
    _write(tmp_path, "pkg/c.py", "from . import core\n")
    graph = build_repo_graph(tmp_path)
    for importer in ("pkg/sub/a.py", "pkg/b.py", "pkg/c.py"):
        targets = [n.node_id for n in graph.neighbors(importer, EdgeKind.IMPORTS)]
        assert "pkg/core.py" in targets, importer


def test_a_truncated_repo_map_keeps_the_most_used_files(tmp_path) -> None:
    for i in range(30):
        _write(tmp_path, f"a_{i:02}.py", f"def filler_{i}():\n    return {i}\n")
    _write(tmp_path, "z_core.py", "def shared():\n    return 1\n")
    for i in range(5):
        _write(
            tmp_path,
            f"m_{i}.py",
            f"from z_core import shared\ndef use_{i}():\n    return shared()\n",
        )
    out = build_repo_graph(tmp_path).repo_map(max_chars=300)
    assert "z_core.py" in out
