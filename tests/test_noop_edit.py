"""An edit that changes nothing must not be reported as a success."""

from __future__ import annotations

import pytest

from squishy.tools.base import ToolContext
from squishy.tools.fs import _edit_file, _read_file


@pytest.mark.parametrize("replace_all", [False, True])
async def test_identical_strings_are_refused(tmp_path, replace_all: bool) -> None:
    target = tmp_path / "a.py"
    target.write_text("def f():\n    return 1\n")
    ctx = ToolContext(working_dir=str(tmp_path), use_sandbox=False)
    await _read_file({"path": "a.py"}, ctx)
    result = await _edit_file(
        {
            "path": "a.py",
            "old_str": "    return 1",
            "new_str": "    return 1",
            "replace_all": replace_all,
        },
        ctx,
    )
    assert not result.success
    assert "identical" in result.error
    assert target.read_text() == "def f():\n    return 1\n"
