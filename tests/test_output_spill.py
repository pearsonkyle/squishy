"""Output cut from a tool result is kept on disk, not lost."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from squishy.tools.base import ToolContext
from squishy.tools.fs import _read_file, _search_files
from squishy.tools.shell import _run_command
from squishy.tools.spill import MAX_SPILL_BYTES, SLOTS, OutputSpill

_LONG = "seq 1 5000; echo NEEDLE; seq 5001 10000"


async def test_truncated_output_is_saved_and_readable(tmp_path) -> None:
    ctx = ToolContext(working_dir=str(tmp_path), use_sandbox=False)
    result = await _run_command({"command": _LONG}, ctx)
    assert result.data["truncated"]
    assert "NEEDLE" not in result.data["stdout"]
    path = result.data["full_output"]
    assert "NEEDLE" in Path(path).read_text()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    # The model can actually open it, although it is outside the repo.
    read = await _read_file({"path": path, "offset": 5000, "limit": 2}, ctx)
    assert read.success and "NEEDLE" in str(read.data)


async def test_short_output_saves_nothing(tmp_path) -> None:
    ctx = ToolContext(working_dir=str(tmp_path), use_sandbox=False)
    result = await _run_command({"command": "echo hi"}, ctx)
    assert "full_output" not in result.data


async def test_the_same_output_keeps_the_same_path(tmp_path) -> None:
    """A new path every time would make a repeated command look new."""
    ctx = ToolContext(working_dir=str(tmp_path), use_sandbox=False)
    first = await _run_command({"command": _LONG}, ctx)
    second = await _run_command({"command": _LONG}, ctx)
    assert first.data["full_output"] == second.data["full_output"]


def test_old_files_are_dropped_and_huge_output_is_capped() -> None:
    spill = OutputSpill()
    paths = [spill.save(f"output {i}".encode()) for i in range(SLOTS + 2)]
    assert [os.path.exists(p) for p in paths] == [False, False] + [True] * SLOTS
    big = spill.save(b"x" * (MAX_SPILL_BYTES + 10))
    assert os.path.getsize(big) == MAX_SPILL_BYTES


def test_a_failure_to_write_is_not_an_error(monkeypatch) -> None:
    def _fail(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr("tempfile.mkdtemp", _fail)
    assert OutputSpill().save(b"data") is None


async def test_saved_output_can_be_searched(tmp_path) -> None:
    ctx = ToolContext(working_dir=str(tmp_path), use_sandbox=False)
    result = await _run_command({"command": _LONG}, ctx)
    found = await _search_files(
        {"pattern": "NEEDLE", "path": result.data["full_output"]}, ctx
    )
    assert found.success and "NEEDLE" in str(found.data)
