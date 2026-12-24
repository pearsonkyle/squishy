"""Draw the README's harness comparison: ``python scripts/figures/make_figures.py``.

Numbers come from agent-loop-bench runs on Gemma 4 E4B Coder (see the README).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[2] / "docs" / "images"
HARNESSES = ("squishy", "Pi", "OpenCode", "goose", "mini-swe-agent")
HIGHLIGHT = "squishy"


@dataclass(frozen=True)
class Panel:
    title: str
    hint: str
    values: tuple[float | None, ...]  # in HARNESSES order; None = not published
    fmt: str


PANELS = (
    Panel("Tasks passed, of 48", "higher is better", (31, 28, 23, 22, 11), "{:.0f}"),
    Panel(
        "Prompt tokens, all runs", "lower is better",
        (0.85, None, 2.09, 0.72, 0.62), "{:.2f}M",
    ),
    Panel(
        "Context before step one", "lower is better",
        (1556, 1356, 6521, 1382, 857), "{:,.0f}",
    ),
)

THEMES = {
    "light": {"ink": "#191919", "muted": "#666666", "accent": "#257de0", "bar": "#b8b8b8"},
    "dark": {"ink": "#efefef", "muted": "#9c9c9c", "accent": "#338ced", "bar": "#5c5c5c"},
}

_LABELS, _PANEL, _GAP, _BAR_MAX = 120, 230, 24, 165
_TOP, _ROW, _BAR = 52, 30, 16


def _bar(x: float, y: float, width: float, fill: str) -> str:
    """A bar square at the baseline, rounded at the data end."""
    r = min(4.0, width)
    return (
        f'<path fill="{fill}" d="M{x} {y}h{width - r:.1f}q{r} 0 {r} {r}'
        f'v{_BAR - 2 * r}q0 {r} -{r} {r}h-{width - r:.1f}z"/>'
    )


def _text(x: float, y: float, body: str, fill: str, extra: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y}" fill="{fill}"{extra}>{escape(body)}</text>'


def render(theme: str) -> str:
    """The figure as SVG for a ``light`` or ``dark`` page."""
    c = THEMES[theme]
    width = _LABELS + len(PANELS) * _PANEL + (len(PANELS) - 1) * _GAP
    height = _TOP + len(HARNESSES) * _ROW + 4
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" font-size="13" '
        'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
        "<title>Harness comparison on Gemma 4 E4B Coder</title>",
    ]
    for row, name in enumerate(HARNESSES):
        bold = ' font-weight="600"' if name == HIGHLIGHT else ""
        out.append(_text(
            _LABELS - 10, _TOP + row * _ROW + 13, name, c["ink"],
            f' text-anchor="end"{bold}',
        ))
    for col, panel in enumerate(PANELS):
        x = _LABELS + col * (_PANEL + _GAP)
        top = max(v for v in panel.values if v is not None)
        out.append(_text(x, 18, panel.title, c["ink"], ' font-weight="600"'))
        out.append(_text(x, 36, panel.hint, c["muted"], ' font-size="12"'))
        for row, (name, value) in enumerate(zip(HARNESSES, panel.values, strict=True)):
            y = _TOP + row * _ROW
            if value is None:
                out.append(_text(x + 6, y + 13, "not published", c["muted"]))
                continue
            length = round(value / top * _BAR_MAX, 1)
            out.append(_bar(x, y, length, c["accent" if name == HIGHLIGHT else "bar"]))
            out.append(_text(x + length + 6, y + 13, panel.fmt.format(value), c["ink"]))
        out.append(
            f'<line x1="{x}" y1="{_TOP - 6}" x2="{x}" y2="{height - 4}" '
            f'stroke="{c["muted"]}" stroke-width="1"/>'
        )
    return "\n".join([*out, "</svg>", ""])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (OUT / f"benchmarks-{theme}.svg").write_text(render(theme), encoding="utf-8")


if __name__ == "__main__":
    main()
