"""Keep output that a tool result had to cut.

A truncated result used to be the only copy: to see the middle, the model had
to run the command again -- slow, and wrong for a command that is not safe to
repeat. The full text now goes to a private temp file the file tools can read.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading

SLOTS = 8
MAX_SPILL_BYTES = 10 * 1024 * 1024


class OutputSpill:
    """A small ring of output files in a directory only this user can read."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dir: str | None = None
        self._paths: list[str] = []

    def save(self, output: bytes) -> str | None:
        """Write ``output`` and return its path, or ``None`` if it cannot.

        The name comes from the content, so the same output gives the same
        path and repeat detection still sees a repeat.
        """
        output = output[:MAX_SPILL_BYTES]
        digest = hashlib.blake2b(output, digest_size=8).hexdigest()
        with self._lock:
            try:
                if self._dir is None or not os.path.isdir(self._dir):
                    self._dir = tempfile.mkdtemp(prefix="squishy-output-")
                path = os.path.join(self._dir, f"{digest}.txt")
                if not os.path.exists(path):
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
                        handle.write(output)
            except OSError:
                return None
            if path in self._paths:
                self._paths.remove(path)
            self._paths.append(path)
            while len(self._paths) > SLOTS:
                stale = self._paths.pop(0)
                if os.path.exists(stale):
                    os.remove(stale)
        return path
