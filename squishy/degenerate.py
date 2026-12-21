"""Catch a streamed reply that has degenerated into repeating itself.

agent-loop-bench calls this a ``text_loop``: one response whose text or
reasoning becomes the same span over and over until the token cap. On a CPU
that is minutes of generation producing nothing, and the transcript it
leaves behind teaches the next turn to do it again. The watch sees it while
the reply is still streaming, so the client can stop the request and the
loop can keep only the part before the repetition.

The test is exact periodicity of the tail: the last ``L`` characters equal
themselves shifted by a period ``p``, with ``L`` long enough that a markdown
rule or a column of similar code lines cannot qualify. Code lines that merely
*look* alike (``x_1 = f(1)``, ``x_2 = f(2)``) differ in their digits and are
never periodic.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RepetitionWatch:
    # The periodic tail must span at least this many characters...
    min_span: int = 600
    # ...and contain at least this many copies of the repeating unit.
    min_copies: int = 6
    max_period: int = 400
    # Check every `stride` new characters; a full check is ~max_period slice
    # compares, so checking per chunk would dominate a fast stream.
    stride: int = 64
    _buf: list[str] = field(default_factory=list)
    _len: int = 0
    _since: int = 0
    _tail: str = ""
    tripped: bool = False
    period: int = 0
    # Offset into the full text where the periodic run begins.
    start: int = 0

    def feed(self, chunk: str) -> bool:
        """Add streamed text; True once the reply is degenerate."""
        if self.tripped or not chunk:
            return self.tripped
        self._buf.append(chunk)
        self._len += len(chunk)
        self._since += len(chunk)
        window = self.max_period * self.min_copies + self.min_span
        self._tail = (self._tail + chunk)[-window:]
        if self._since < self.stride:
            return False
        self._since = 0
        self.tripped = self._check(self._tail)
        return self.tripped

    def text(self) -> str:
        return "".join(self._buf)

    def kept_text(self) -> str:
        """The reply up to where the repetition began, plus one copy of it."""
        full = self.text()
        if not self.tripped:
            return full
        return full[: self.start + self.period].rstrip()

    def _check(self, tail: str) -> bool:
        n = len(tail)
        for p in range(1, min(self.max_period, n // self.min_copies) + 1):
            span = max(self.min_span, p * self.min_copies)
            if span > n:
                break
            seg = tail[-span:]
            if seg[:-p] != seg[p:]:
                continue
            # Extend backwards to find where the periodic run starts.
            run = span
            while run < n and tail[n - run - 1] == tail[n - run - 1 + p]:
                run += 1
            self.period = p
            self.start = self._len - run
            return True
        return False


__all__ = ["RepetitionWatch"]
