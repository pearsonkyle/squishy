"""pyproject.toml and squishy.__version__ must name the same release."""

from __future__ import annotations

import re
from pathlib import Path

import squishy


def test_versions_agree() -> None:
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert match is not None
    assert match.group(1) == squishy.__version__
