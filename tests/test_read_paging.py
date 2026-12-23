"""Paging through a large file must not trip the repeat-read guard.

read_file's own description tells the model to page with offset/limit. The
per-path cap counted every read regardless of range, so following that
instruction on a big file got refused — the top tool failure in two
consecutive sweeps (106, then 131).
"""
from __future__ import annotations

import pytest

from squishy.tools import dispatch


@pytest.fixture
def big(tmp_path):
    (tmp_path / "big.py").write_text("".join(f"line {i}\n" for i in range(4000)))
    return tmp_path


async def test_sequential_paging_is_never_refused(ctx, big):
    ctx.working_dir = str(big)
    for offset in range(0, 4000, 200):
        res = await dispatch(
            "read_file", {"path": "big.py", "offset": offset, "limit": 200}, ctx)
        assert res.success, f"refused at offset {offset}: {res.error}"


async def test_circling_back_over_the_same_region_is_still_refused(ctx, big):
    """The actual pathology: re-reading content you already have."""
    ctx.working_dir = str(big)
    last = None
    for offset in (0, 5, 10, 15, 20, 25):
        last = await dispatch(
            "read_file", {"path": "big.py", "offset": offset, "limit": 200}, ctx)
    assert not last.success
    assert "already read these lines" in last.error


async def test_the_refusal_points_somewhere_useful(ctx, big):
    ctx.working_dir = str(big)
    last = None
    for offset in (0, 2, 4, 6, 8, 10):
        last = await dispatch(
            "read_file", {"path": "big.py", "offset": offset, "limit": 500}, ctx)
    assert not last.success
    # Must suggest the way forward, not just say no.
    assert "offset" in last.error and "edit_file" in last.error


async def test_reading_a_distant_region_after_a_refusal_works(ctx, big):
    ctx.working_dir = str(big)
    for offset in (0, 1, 2, 3, 4, 5):
        await dispatch("read_file", {"path": "big.py", "offset": offset, "limit": 100}, ctx)
    res = await dispatch(
        "read_file", {"path": "big.py", "offset": 3000, "limit": 100}, ctx)
    assert res.success, res.error


async def test_an_oversized_read_says_which_lines_it_returned(ctx, tmp_path):
    """gemma4-e4b on trap-big-log: a 6000-line log came back middle-snipped by
    the output cap while `returned_lines` still said 6000. The model took the
    fragment for the whole file, guessed the line format wrong, and gave up.
    """
    import json

    lines = [f"2026-11-01T00:00:{i % 60:02d}Z INFO req-{i:08x} handled GET /v2/items in 4 ms"
             for i in range(6000)]
    (tmp_path / "app.log").write_text("\n".join(lines) + "\n")
    ctx.working_dir = str(tmp_path)
    ctx.max_tool_output_chars = 32_000
    res = await dispatch("read_file", {"path": "app.log"}, ctx)
    assert res.success
    shown = res.data["returned_lines"]
    assert 0 < shown < 6000
    assert res.data["content"].splitlines() == lines[:shown]
    assert f"offset={shown}" in res.data["note"]
    assert "6000" in res.data["note"]
    msg = res.to_message(ctx.max_tool_output_chars)
    assert "chars snipped" not in msg
    assert json.loads(msg.split("\n\n[")[0])["returned_lines"] == shown


async def test_continuing_from_the_suggested_offset_is_not_refused(ctx, tmp_path):
    (tmp_path / "app.log").write_text("".join(f"{'x' * 80} {i}\n" for i in range(3000)))
    ctx.working_dir = str(tmp_path)
    first = await dispatch("read_file", {"path": "app.log"}, ctx)
    nxt = first.data["returned_lines"]
    second = await dispatch("read_file", {"path": "app.log", "offset": nxt}, ctx)
    assert second.success
    assert second.data["content"].splitlines()[0].endswith(f" {nxt}")
