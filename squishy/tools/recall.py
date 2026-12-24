"""`recall` tool — search over the repo index.
 
Ranks tree nodes twice -- name/path/summary matching, and BM25 over everything
written about a symbol (full docstrings, when the graph exists) -- and fuses
the two. Returns the top-K matching subtrees trimmed to `depth` children deep.
Enough for the model to decide what to `read_file` next.
"""
 
from __future__ import annotations
 
import json
import re
from typing import Any
 
from squishy.graph import CodeGraph, load_graph, textsearch
from squishy.index.model import Node
from squishy.index.store import index_path, load_index
from squishy.tools.base import Tool, ToolContext, ToolResult
from squishy.tools.graph import graph_for
 
MAX_RESULTS = 25
DEFAULT_LIMIT = 10
DEFAULT_DEPTH = 2
# Results are capped by token budget as well as count, so a recall over big
# classes can't quietly cost thousands of tokens.
DEFAULT_TOKEN_BUDGET = 1200
 
_TOKEN_RX = re.compile(r"[A-Za-z0-9_]+")
# Split camelCase/PascalCase: "JSONQuery" → ["JSON", "Query"]
_CAMEL_RX = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# Path segments that mark lower-priority (non-authored / non-source) code.
# A match under one of these is down-weighted so first-party source ranks
# above tests/examples/vendored code — the single most impactful lexical
# ranking signal. It is a *penalty*, never a filter: these still surface when
# they are the best (or only) match, so exploration is never blocked.
_DOWNRANK_SEGMENTS = frozenset({
    "tests", "test", "vendor", "third_party", "third-party",
    "examples", "example", "docs", "doc", "fixtures", "testdata",
    "site-packages", "node_modules",
})
_DOWNRANK_FACTOR = 0.55


def _is_downranked(path: str) -> bool:
    """True if any path segment marks non-authored / non-source code."""
    if not path:
        return False
    segs = path.lower().replace("\\", "/").split("/")
    if any(s in _DOWNRANK_SEGMENTS for s in segs):
        return True
    # test_*.py / *_test.go style filenames.
    base = segs[-1]
    return base.startswith("test_") or base.endswith(("_test.py", "_test.go"))


def _tokens(s: str) -> set[str]:
    """Extract searchable tokens, splitting snake_case and camelCase."""
    tokens: set[str] = set()
    for raw in _TOKEN_RX.findall(s):
        low = raw.lower()
        if len(low) >= 2:
            tokens.add(low)
        # Also split camelCase/PascalCase sub-words so "JSONQuery" yields
        # {"jsonquery", "json", "query"} and matches query "json_query".
        for part in _CAMEL_RX.findall(raw):
            if len(part) >= 2:
                tokens.add(part.lower())
    return tokens
 
 
def _score(node: Node, q_lower: str, q_tokens: set[str]) -> float:
    name_l = node.name.lower()
    path_l = node.path.lower()
    summary_l = node.summary.lower()

    score = 0.0
    if q_lower and q_lower in name_l:
        score += 10.0 if name_l == q_lower else 6.0
    if q_lower and q_lower in path_l:
        score += 3.0
    if q_lower and q_lower in summary_l:
        score += 2.0

    name_tokens = _tokens(node.name)
    path_tokens = _tokens(node.path)
    summary_tokens = _tokens(node.summary)
 
    score += 4.0 * len(q_tokens & name_tokens)
    score += 1.5 * len(q_tokens & path_tokens)
    score += 1.0 * len(q_tokens & summary_tokens)

    # Small bonus for leaf symbols — only when the node matched at all.
    if score > 0 and node.kind in ("class", "function", "method"):
        score += 0.5
    # Down-weight non-authored / non-source matches so first-party code ranks
    # higher, but never zero them out — they remain available.
    if score > 0 and _is_downranked(node.path):
        score *= _DOWNRANK_FACTOR
    return score
 
 
# Reciprocal-rank fusion: how much a list position counts, and the bonus that
# keeps a symbol the query names outright above any description match.
_RRF_K = 10
_EXACT_BONUS = 1.0
_SYMBOL_KINDS = ("class", "function", "method", "symbol")


def _docstrings(graph: CodeGraph | None) -> dict[tuple[str, str], str]:
    """(path, name) -> full docstring; the index only keeps each first line."""
    if graph is None:
        return {}
    found: dict[tuple[str, str], str] = {}
    for node in graph.all_nodes():
        if node.docstring:
            found[(node.path, node.name)] = node.docstring
    return found


def _ranked(
    root: Node, query: str, graph: CodeGraph | None
) -> list[Node]:
    """Index nodes matching ``query``, best first.

    Fuses two rankings: substring/token matching, which is right for names,
    and BM25 over everything written about a symbol, which finds code from a
    description of what it does.
    """
    nodes = [n for n in root.walk() if n.kind != "repo"]
    docstrings = _docstrings(graph)
    files = {n.path: n for n in nodes if n.kind == "file"}

    def _prose(node: Node) -> str:
        return docstrings.get((node.path, node.name), node.summary)

    documents = []
    for node in nodes:
        texts = [_prose(node)]
        # A module docstring says what its top-level symbols are for.
        if node.kind in ("class", "function") and node.path in files:
            owner = files[node.path]
            texts.append(" ".join(set(textsearch.terms(_prose(owner)))))
        documents.append(textsearch.document(node.name, *texts, path=node.path))

    q_lower = query.strip().lower()
    # "the" and "to" matching a name says nothing about what is wanted.
    q_tokens = _tokens(query) - textsearch.STOPWORDS
    described = textsearch.bm25(documents, query)
    described = [
        s * (_DOWNRANK_FACTOR if _is_downranked(n.path) else 1.0)
        for n, s in zip(nodes, described, strict=True)
    ]
    lexical = [_score(n, q_lower, q_tokens) for n in nodes]

    fused = [0.0] * len(nodes)
    for scores in (lexical, described):
        order = sorted(
            (i for i, s in enumerate(scores) if s > 0),
            key=lambda i: (-scores[i], nodes[i].path, nodes[i].name),
        )
        for position, i in enumerate(order):
            fused[i] += 1 / (_RRF_K + position)

    joined = "_".join(q_lower.split())
    for i, node in enumerate(nodes):
        if fused[i] and node.name.lower().strip("_") in (q_lower, joined):
            fused[i] += _EXACT_BONUS
        if node.kind in _SYMBOL_KINDS:
            fused[i] *= 1.05

    order = sorted(
        (i for i, s in enumerate(fused) if s > 0),
        key=lambda i: (-fused[i], nodes[i].path, nodes[i].name),
    )
    return [nodes[i] for i in order]


def _shown(entry: dict[str, Any]) -> set[tuple[str, str]]:
    """Every (path, name) a trimmed result puts in front of the model."""
    keys = {(entry["path"], entry["name"])}
    for child in entry.get("children", []):
        keys |= _shown(child)
    return keys


def _trim(
    node: Node, depth: int, q_lower: str = "", q_tokens: set[str] | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "kind": node.kind,
        "name": node.name,
        "path": node.path,
    }
    if node.start_line or node.end_line:
        d["lines"] = [node.start_line, node.end_line]
    if node.summary:
        d["summary"] = node.summary
    if depth > 0 and node.children:
        # Surface the children most relevant to the query first, so a matching
        # method in a >8-member class isn't dropped by arbitrary source order.
        qt = q_tokens or set()
        children = sorted(
            node.children,
            key=lambda c: (-_score(c, q_lower, qt), c.name),
        )
        d["children"] = [_trim(c, depth - 1, q_lower, qt) for c in children[:8]]
    return d
 
 
async def _recall(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return ToolResult(False, error="`query` is required (string)")
 
    depth = int(args.get("depth", DEFAULT_DEPTH))
    limit = min(int(args.get("limit", DEFAULT_LIMIT)), MAX_RESULTS)
    depth = max(0, min(depth, 4))
 
    # Cache the loaded index, but invalidate when index.json changes on disk
    # (e.g. after a `/init` rebuild mid-session) so recall never serves a
    # stale tree for the whole session.
    try:
        cur_mtime = index_path(ctx.working_dir).stat().st_mtime
    except OSError:
        cur_mtime = -1.0
    idx = ctx._cached_index
    if idx is None or cur_mtime != ctx._cached_index_mtime:
        idx = load_index(ctx.working_dir)
        ctx._cached_index = idx
        ctx._cached_index_mtime = cur_mtime
    if idx is None:
        return ToolResult(
            False,
            error="no index found. Run /init first to build .squishy/index.json",
        )
 
    q_lower = query.strip().lower()
    q_tokens = _tokens(query)
    if not q_tokens and not q_lower:
        return ToolResult(False, error="query contains no searchable tokens")

    ranked = _ranked(idx.root, query, graph_for(ctx))

    budget = int(args.get("token_budget", DEFAULT_TOKEN_BUDGET))
    results: list[dict[str, Any]] = []
    shown: set[tuple[str, str]] = set()
    used = 0
    repeated = 0
    for node in ranked:
        if len(results) >= limit:
            break
        # Already listed as a child of an earlier result: paying for it twice
        # buys the model nothing.
        if (node.path, node.name) in shown:
            repeated += 1
            continue
        entry = _trim(node, depth, q_lower, q_tokens)
        cost = len(json.dumps(entry, ensure_ascii=False)) // 3.5
        # Always emit the top hit: the whole point is to name the best file.
        if results and used + cost > budget:
            break
        results.append(entry)
        shown |= _shown(entry)
        used += cost

    data: dict[str, Any] = {
        "query": query,
        "results": results,
        "total_matched": len(ranked),
        "returned": len(results),
    }
    if len(results) + repeated < len(ranked):
        # Announce truncation explicitly: silence reads to the model as
        # "there is nothing else", which is exactly when it stops looking.
        data["truncated"] = (
            f"showing {len(results)} of {len(ranked)} matches (~{budget}-token "
            "budget). Narrow the query, raise token_budget, or use search_files "
            "for exhaustive matching."
        )
    return ToolResult(
        True,
        data=data,
        display=f"{len(results)} of {len(ranked)} matches",
    )
 
 
def recall_from_index(
    workspace: str, problem_text: str, limit: int = 8,
) -> list[dict[str, Any]]:
    """Pre-query the repo index using a free-text problem statement.

    Returns a list of ``{kind, name, path, lines, summary}`` dicts for the
    most relevant symbols/files — used to seed the agent with likely-relevant
    code (bench prompt build + post-compaction re-injection). Lives here (not
    in the bench package) so the core loop never imports from ``squishy.bench``.

    When a recalled symbol is a class in a multi-class file, its sibling
    classes are also surfaced so the agent doesn't fix one and miss the rest.
    """
    from squishy.index.store import load_index

    idx = load_index(str(workspace))
    if idx is None:
        return []

    if not _tokens(problem_text):
        return []
    ranked = _ranked(idx.root, problem_text[:2000], load_graph(str(workspace)))

    # Build a path → file-node map once so sibling-class lookup is O(1).
    file_by_path: dict[str, Node] = {}
    for node in idx.root.walk():
        if node.kind == "file":
            file_by_path[node.path] = node

    results: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _emit(node: Node) -> bool:
        key = f"{node.path}:{node.name}"
        if key in seen_keys:
            return False
        seen_keys.add(key)
        results.append(_trim(node, 0))
        return True

    for node in ranked[: limit * 3]:
        if len(results) >= limit:
            break
        if not _emit(node):
            continue
        if node.kind != "class":
            continue
        file_node = file_by_path.get(node.path)
        if file_node is None:
            continue
        for sib in file_node.children:
            if sib.kind != "class" or sib.name == node.name:
                continue
            if len(results) >= limit:
                break
            _emit(sib)

    return results


recall = Tool(
    name="recall",
    description=(
        "Find where something lives in this repo by searching a prebuilt index "
        "of files and symbols. Returns ranked paths with line ranges and "
        "summaries — use it to locate code before reading files. If it returns "
        "nothing useful, fall back to reading and searching directly."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "What you are looking for: a symbol name, or a phrase "
                    "describing the behavior, e.g. 'parses unary operators'."
                ),
            },
            "limit": {
                "type": "integer", "default": DEFAULT_LIMIT,
                "description": "Maximum number of results to return.",
            },
            "token_budget": {
                "type": "integer",
                "default": DEFAULT_TOKEN_BUDGET,
                "description": "Max tokens of results; raise if truncated",
            },
            "depth": {
                "type": "integer",
                "default": DEFAULT_DEPTH,
                "description": "How many child levels to include per result",
            },
        },
        "required": ["query"],
    },
    run=_recall,
)
 
RECALL_TOOLS: list[Tool] = [recall]
 
 
__all__ = ["recall", "recall_from_index", "RECALL_TOOLS"]