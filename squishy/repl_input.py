"""Tab completion for the REPL: slash commands and ``@file`` mentions."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

SLASH_COMMANDS: dict[str, str] = {
    "/help": "list commands",
    "/goal": "work until a check passes",
    "/mode": "edits or yolo",
    "/status": "model, mode, context, goal",
    "/context": "what fills the context window",
    "/compact": "fold old steps now",
    "/clear": "new conversation",
    "/init": "index the repo",
    "/mcp": "manage MCP servers",
    "/session": "show session id",
    "/sessions": "list recent sessions",
    "/export": "export session as JSONL",
    "/quit": "exit",
}
_MAX_FILES = 50


class SquishyCompleter(Completer):
    def __init__(self, working_dir: str) -> None:
        self._root = Path(working_dir).resolve()

    def get_completions(
        self, document: Document, complete_event: CompleteEvent | None
    ) -> Iterator[Completion]:
        text = document.text_before_cursor
        if text.startswith("/") and " " not in text:
            for name, meta in SLASH_COMMANDS.items():
                if name.startswith(text):
                    yield Completion(name, -len(text), display_meta=meta)
            return
        word = text.rsplit(maxsplit=1)[-1] if text and not text[-1].isspace() else ""
        if word.startswith("@"):
            yield from self._files(word[1:])

    def _files(self, typed: str) -> Iterator[Completion]:
        """Entries under the working directory only."""
        head, _, stem = typed.rpartition("/")
        folder = (self._root / head).resolve()
        if not folder.is_relative_to(self._root):
            return
        try:
            with os.scandir(folder) as entries:
                found = sorted(
                    e.name + ("/" if e.is_dir() else "")
                    for e in entries
                    if e.name.startswith(stem)
                    and (stem.startswith(".") or not e.name.startswith("."))
                )
        except OSError:
            return
        for name in found[:_MAX_FILES]:
            yield Completion(name, -len(stem))
