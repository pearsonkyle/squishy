"""Score `recall` on fixed queries about this repository, without a model.

usage: PYTHONPATH=. python scripts/retrieval/eval_recall.py [REPO]

A query hits when a wanted name appears among the results (children included,
since the model sees them). Indexes a throwaway copy, so REPO is untouched.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from squishy.graph import build_repo_graph
from squishy.index import _build_index_async, save_index
from squishy.tools.base import ToolContext
from squishy.tools.recall import recall

DESCRIPTIONS: list[tuple[str, set[str]]] = [
    ("stream repeating itself cut off", {"RepetitionWatch"}),
    ("retry notice temporary error", {"is_transient", "_is_transient", "apply"}),
    ("detect the agent looping on the same tool call", {"LoopGuard"}),
    ("shrink old history when the context window fills up", {"fold_history"}),
    ("summarize the conversation with the model when too long", {"compact_messages"}),
    ("fix broken assistant and tool message pairing", {"normalize_messages"}),
    ("ask the user before running a shell command", {"check_permission", "tool_restrictions.py"}),
    ("translate other harness tool names to ours", {"tool_aliases.py", "canonical_tool_name", "normalize_call"}),
    ("parse tool calls the model wrote as plain text", {"_json_calls_from_text", "_parse_json_tool_calls", "_parse_xml_tool_calls"}),
    ("reject sampling settings that squishy controls", {"validate_sampling"}),
    ("skip files listed in gitignore", {"gitignore.py", "load_gitignore"}),
    ("check whether the repo index is out of date", {"staleness.py", "describe_staleness", "_check_index_staleness"}),
    ("find the closest matching text when an edit fails", {"_symbol_hint", "_edit_file"}),
    ("warn the model it is running out of turns", {"pressure.py", "apply"}),
    ("connect to external MCP servers", {"MCPClient", "MCPManager"}),
    ("run a batch of benchmark instances concurrently", {"run_batch", "runner.py"}),
    ("clone a repo and capture the patch for SWE-bench", {"swebench.py"}),
    ("which files import or call this symbol", {"impact", "callers", "impact_of"}),
    ("fetch a web page", {"web.py", "_fetch_url"}),
    ("save and resume a chat session", {"session.py", "Session", "append_messages"}),
]

# Written after `recall` was first changed and before any further tuning: score
# changes against these, do not tune to them.
HELDOUT: list[tuple[str, set[str]]] = [
    ("undo the last file change", {"fs.py"}),
    ("block requests to private network addresses", {"_ssrf_check", "_host_is_blocked", "_is_blocked_ip"}),
    ("write the AGENTS.md summary of the project", {"save_agents_md", "agents_md.py"}),
    ("delete old cached summaries", {"prune_stale_summaries"}),
    ("turn an HTML page into readable text", {"_html_to_text"}),
    ("render a tree of symbols for a file instead of its contents", {"fs.py"}),
    ("generate descriptions for undocumented files with the model", {"summarize.py"}),
    ("show how much of the context window is used", {"context_breakdown"}),
    ("remove the model's XML tool markup from its reply", {"_strip_xml_tool_calls"}),
    ("decide which tools a permission mode allows", {"check_permission", "tool_restrictions.py"}),
]

NAMES: list[tuple[str, set[str]]] = [
    ("fold_history", {"fold_history"}),
    ("LoopGuard", {"LoopGuard"}),
    ("RepetitionWatch", {"RepetitionWatch"}),
    ("validate sampling", {"validate_sampling"}),
    ("dispatch", {"dispatch"}),
    ("Display", {"Display"}),
]


def _names(node: dict[str, Any]) -> set[str]:
    found = {node["name"]}
    for child in node.get("children", []):
        found |= _names(child)
    return found


async def _score(queries: list[tuple[str, set[str]]], ctx: ToolContext) -> dict[str, float]:
    hit1 = hit5 = 0
    reciprocal = chars = 0.0
    for query, wanted in queries:
        result = await recall.run({"query": query}, ctx)
        results = result.data["results"]
        chars += len(json.dumps(results))
        rank = next(
            (i for i, n in enumerate(results, 1) if wanted & _names(n)), None
        )
        hit1 += rank == 1
        hit5 += rank is not None and rank <= 5
        reciprocal += 1 / rank if rank else 0.0
        if rank is None or rank > 5:
            print(f"    miss: {query!r} (rank {rank})")
    n = len(queries)
    return {"n": n, "hit@1": hit1, "hit@5": hit5, "mrr": round(reciprocal / n, 2),
            "chars": round(chars / n)}


async def main() -> None:
    source = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        shutil.copytree(source / "squishy", repo / "squishy")
        shutil.copytree(source / "tests", repo / "tests")
        save_index(str(repo), await _build_index_async(str(repo)))
        build_repo_graph(repo)
        ctx = ToolContext(working_dir=str(repo))
        for label, queries in (("descriptions", DESCRIPTIONS), ("held-out", HELDOUT), ("names", NAMES)):
            print(label, await _score(queries, ctx))


if __name__ == "__main__":
    asyncio.run(main())
