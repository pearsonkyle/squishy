"""`recall` on descriptions of behaviour, not just names."""

from __future__ import annotations

from pathlib import Path

from squishy.graph import build_repo_graph
from squishy.index import _build_index_async, save_index
from squishy.tools.base import ToolContext
from squishy.tools.recall import recall, recall_from_index


def _write(root: Path, rel: str, body: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


async def _index(root: Path, graph: bool = True) -> ToolContext:
    save_index(str(root), await _build_index_async(str(root)))
    if graph:
        build_repo_graph(root)
    return ToolContext(working_dir=str(root))


async def _results(ctx: ToolContext, query: str) -> list[dict]:
    return (await recall.run({"query": query}, ctx)).data["results"]


def _names(node: dict) -> list[str]:
    return [node["name"], *(n for c in node.get("children", []) for n in _names(c))]


def _fixture(root: Path) -> None:
    _write(
        root,
        "watch.py",
        '"""Stream guard.\n\nStops a reply that keeps repeating itself."""\n'
        "class RepetitionWatch:\n    def feed(self, chunk):\n        return False\n",
    )
    _write(
        root,
        "retry.py",
        'def is_transient(msg):\n    """Judge an error.\n\n'
        '    Temporary ones are worth retrying."""\n    return True\n',
    )
    for i in range(6):
        _write(root, f"other_{i}.py", f"def unrelated_{i}():\n    return {i}\n")


async def test_words_below_the_first_docstring_line_are_searched(tmp_path) -> None:
    _fixture(tmp_path)
    ctx = await _index(tmp_path)
    top = await _results(ctx, "stream that repeats itself")
    assert "RepetitionWatch" in _names(top[0])
    top = await _results(ctx, "retry temporary errors")
    assert "is_transient" in _names(top[0])


async def test_word_forms_match_without_a_graph(tmp_path) -> None:
    _write(
        tmp_path, "a.py", 'def fold():\n    """Folding old messages."""\n    return 1\n'
    )
    ctx = await _index(tmp_path, graph=False)
    assert "fold" in _names((await _results(ctx, "folded message"))[0])


async def test_an_exact_name_stays_first(tmp_path) -> None:
    _write(tmp_path, "a.py", "def load():\n    return 1\n")
    _write(
        tmp_path,
        "b.py",
        '"""load load load"""\ndef load_all_the_things():\n    """load load"""\n',
    )
    ctx = await _index(tmp_path)
    assert (await _results(ctx, "load"))[0]["name"] == "load"


async def test_a_symbol_already_shown_under_its_file_is_not_repeated(tmp_path) -> None:
    _fixture(tmp_path)
    ctx = await _index(tmp_path)
    shown = [n for r in await _results(ctx, "watch.py") for n in _names(r)]
    assert shown.count("RepetitionWatch") == 1


async def test_nonsense_finds_nothing(tmp_path) -> None:
    _fixture(tmp_path)
    ctx = await _index(tmp_path)
    assert await _results(ctx, "zzqx flurble") == []


async def test_recall_from_index_uses_the_same_ranking(tmp_path) -> None:
    _fixture(tmp_path)
    await _index(tmp_path)
    pointers = recall_from_index(str(tmp_path), "stream that repeats itself")
    assert any(
        p["name"] in ("RepetitionWatch", "watch.py") for p in pointers[:2]
    )


async def test_filler_words_do_not_count_as_matches(tmp_path) -> None:
    _write(tmp_path, "the_to.py", "def the_of_to():\n    return 1\n")
    _write(tmp_path, "gc.py", 'def sweep():\n    """Delete stale entries."""\n')
    ctx = await _index(tmp_path)
    results = await _results(ctx, "the way to delete the stale entries of it")
    assert "sweep" in _names(results[0])
    assert all("the_of_to" not in _names(r) for r in results)
