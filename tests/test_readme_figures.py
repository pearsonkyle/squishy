"""The README's figures are generated, committed and in step with the data."""

from __future__ import annotations

import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _generator():
    path = ROOT / "scripts" / "figures" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_committed_figure_matches_the_generator(theme: str) -> None:
    svg = (ROOT / "docs" / "images" / f"benchmarks-{theme}.svg").read_text()
    assert svg == _generator().render(theme)
    ET.fromstring(svg)


def test_figure_shows_every_value_and_admits_the_gap() -> None:
    svg = _generator().render("light")
    for label in ("31", "28", "23", "22", "11", "not published"):
        assert f">{label}<" in svg


def test_readme_links_resolve() -> None:
    readme = (ROOT / "README.md").read_text()
    targets = re.findall(r'(?:\]\(|src="|srcset=")((?!http|#)[^)"#\s]+)', readme)
    assert "docs/images/benchmarks-dark.svg" in targets
    assert [t for t in targets if not (ROOT / t).exists()] == []
