"""search_files with `path` naming one file, not a directory.

gemma4-e4b on trap-big-log searched `logs/app.log` for `ERROR.*E4417` and got
`ValueError: invalid literal for int() with base 10: '2026-11-05T01'`: given a
single file, ripgrep leaves the filename out, so the parser took the
timestamp for a line number. Without ripgrep, os.walk over a file found
nothing and reported zero matches, which is worse.
"""

from __future__ import annotations

import shutil

import pytest

from squishy.tools import dispatch

LOG = "".join(
    f"2026-11-05T01:{i % 60:02d}:00Z INFO req-{i:08x} ok\n" for i in range(50)
) + "2026-11-05T01:59:59Z ERROR req-7c41d09e code=E4417 boom\n"


@pytest.fixture
def log_dir(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "app.log").write_text(LOG)
    return tmp_path


@pytest.mark.parametrize("use_rg", [True, False])
async def test_searching_one_file_finds_the_line(ctx, log_dir, monkeypatch, use_rg):
    if use_rg and not shutil.which("rg"):
        pytest.skip("ripgrep not installed")
    if not use_rg:
        monkeypatch.setattr("squishy.tools.fs.shutil.which", lambda _name: None)
    ctx.working_dir = str(log_dir)
    res = await dispatch("search_files", {"path": "logs/app.log", "pattern": "ERROR.*E4417"}, ctx)
    assert res.success, res.error
    assert res.data["count"] == 1
    hit = res.data["matches"][0]
    assert hit["line"] == 51
    assert "req-7c41d09e" in hit["text"]
    assert hit["file"].endswith("app.log")
