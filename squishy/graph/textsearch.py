"""Find symbols by what they do, when no name matches.

Name search cannot answer a description of behaviour: its words live in
docstrings, not in symbol names. This is a small BM25
ranking over identifier words and docstrings -- in memory, no index to build,
no dependency.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from squishy.graph.models import Node, NodeKind, is_test_path

_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b|_|\d)|[A-Z]?[a-z]+|\d+")
STOPWORDS = frozenset("""
    a an and are as at be been by can class code do does file find for from
    function has have how if in into is it its itself method module of on or
    so that the their them then there this to was we what when where which
    who why will with
""".split())  # noqa: SIM905
_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ed", "s")
_NAME_WEIGHT = 3
_K1, _B = 1.2, 0.75


def _stem(word: str) -> str:
    """Crude on purpose: it only has to map a word's forms onto one another."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            if suffix in ("ing", "ed") and word[-1] == word[-2] not in "aeiouls":
                word = word[:-1]
            break
    # "message" and "messages" must meet at the same stem.
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def terms(text: str) -> list[str]:
    """Lowercased, stemmed words of prose or identifiers, stopwords removed."""
    words = (w.lower() for w in _WORD.findall(text))
    return [_stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


def _document(node: Node, module_doc: str) -> Counter[str]:
    doc: Counter[str] = Counter()
    for term in terms(node.name):
        doc[term] += _NAME_WEIGHT
    doc.update(terms(node.docstring or ""))
    # The module docstring describes what its top-level symbols are for.
    if node.kind in (NodeKind.CLASS, NodeKind.FUNCTION):
        doc.update(set(terms(module_doc)))
    return doc


def bm25(docs: list[Counter[str]], query: str) -> list[float]:
    """One score per document; 0.0 when it shares too few words with ``query``.

    A hit must share at least two query words (one, for a one-word query), so a
    query about nothing in the repo still comes back empty.
    """
    wanted = set(terms(query))
    if not wanted or not docs:
        return [0.0] * len(docs)
    average = sum(sum(d.values()) for d in docs) / len(docs) or 1.0
    frequency = Counter(t for d in docs for t in wanted & d.keys())
    needed = min(2, len(wanted))

    scores: list[float] = []
    for doc in docs:
        matched = wanted & doc.keys()
        if len(matched) < needed:
            scores.append(0.0)
            continue
        length = _K1 * (1 - _B + _B * sum(doc.values()) / average)
        scores.append(
            sum(
                math.log(1 + (len(docs) - frequency[t] + 0.5) / (frequency[t] + 0.5))
                * doc[t] * (_K1 + 1) / (doc[t] + length)
                for t in matched
            )
        )
    return scores


def rank(nodes: list[Node], query: str, limit: int = 3) -> list[Node]:
    """Graph symbols and files ranked by how well their words match ``query``."""
    module_docs = {
        n.path: n.docstring or "" for n in nodes if n.kind is NodeKind.FILE
    }
    scores = bm25(
        [_document(n, module_docs.get(n.path, "")) for n in nodes], query
    )
    scored: list[tuple[float, str, Node]] = []
    for node, score in zip(nodes, scores, strict=True):
        if not score:
            continue
        if is_test_path(node.path):
            score *= 0.4
        if node.kind is NodeKind.CLASS:
            score *= 1.2
        scored.append((score, node.node_id, node))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [node for _, _, node in scored[:limit]]


def document(name: str, *texts: str, path: str = "") -> Counter[str]:
    """A weighted bag of words: the name counts most, then path and prose."""
    doc: Counter[str] = Counter()
    for term in terms(name):
        doc[term] += _NAME_WEIGHT
    doc.update(terms(path))
    for text in texts:
        doc.update(terms(text))
    return doc
