"""Async shell execution tool. Docker sandbox when available, subprocess otherwise."""
 
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
from typing import Any

from squishy.tools.base import Tool, ToolContext, ToolResult

DEFAULT_TIMEOUT = 60
OUTPUT_CAP_STDOUT = 8000
OUTPUT_CAP_STDERR = 4000
# Max lines to keep per individual failure block in pytest output.
_PYTEST_FAILURE_BLOCK_CAP = 40
# Host env vars that are safe to forward into the sandbox. Everything else
# (API keys, tokens, local paths) is dropped so a stray `env` call can't
# exfiltrate the agent's credentials.
SANDBOX_ALLOWED_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TERM")


def _cap_output(raw: bytes, cap: int) -> tuple[str, bool]:
    """Return (decoded-and-capped, truncated?).

    Keeps a third of the budget from the head and two thirds from the tail,
    the split the Pi-family harnesses use. The tail holds the traceback and
    the test summary; the head holds what a tail-only cut threw away -- the
    first compiler error (the one that matters; the rest cascade from it),
    a usage line, the header of a listing. A marker in the middle says how
    much was dropped, so the model knows it did not see everything.
    """
    text = raw.decode("utf-8", errors="replace")
    if len(text) <= cap:
        return text, False
    head_n = cap // 3
    tail_n = cap - head_n
    dropped = len(text) - head_n - tail_n
    head = text[:head_n]
    # Cut the head at a line boundary when one is near, so no line is split.
    nl = head.rfind("\n")
    if nl > head_n // 2:
        dropped += len(head) - nl - 1
        head = head[: nl + 1]
    marker = f"\n…<truncated {dropped} chars>…\n"
    return head + marker + text[-tail_n:], True
 
 
def _looks_like_pytest(text: str) -> bool:
    """Heuristic: does this look like pytest output?"""
    markers = ("= FAILURES =", "short test summary info", "FAILED ", "passed", "failed")
    count = sum(1 for m in markers if m in text)
    return count >= 2


def _smart_cap_pytest(raw: bytes, cap: int) -> tuple[str, bool]:
    """Truncate pytest output while preserving failure details.

    Keeps: failure blocks (FAILURES section), short test summary, final
    summary line. Trims: passing test dots/lines and verbose pass output.
    Falls back to generic _cap_output if the result is still too large.
    """
    text = raw.decode("utf-8", errors="replace")
    if len(text) <= cap:
        return text, False

    lines = text.splitlines()
    kept: list[str] = []
    in_failures_section = False
    in_failure_block = False
    failure_block_lines = 0
    in_summary = False

    for line in lines:
        # Detect the FAILURES section header
        if "= FAILURES =" in line or "= ERRORS =" in line:
            in_failures_section = True
            in_failure_block = False
            kept.append(line)
            continue

        # Detect individual failure block headers (underlined test names)
        if in_failures_section and line.startswith("_") and line.endswith("_"):
            in_failure_block = True
            failure_block_lines = 0
            kept.append(line)
            continue

        # End of FAILURES section (next separator line)
        if in_failures_section and line.startswith("=") and ("passed" in line or "failed" in line or "error" in line):
            in_failures_section = False
            in_failure_block = False
            kept.append(line)
            continue

        # Keep failure block lines (capped per block)
        if in_failure_block:
            failure_block_lines += 1
            if failure_block_lines <= _PYTEST_FAILURE_BLOCK_CAP:
                kept.append(line)
            elif failure_block_lines == _PYTEST_FAILURE_BLOCK_CAP + 1:
                kept.append("    ... (failure block truncated)")
            continue

        # Keep non-block lines in failures section (e.g., between blocks)
        if in_failures_section:
            kept.append(line)
            continue

        # Detect short test summary section
        if "short test summary info" in line:
            in_summary = True
            kept.append(line)
            continue

        if in_summary:
            kept.append(line)
            continue

        # Keep lines with FAILED, ERROR, or warnings
        if "FAILED " in line or "ERROR " in line or "ERRORS " in line:
            kept.append(line)
            continue

        # Keep the final summary line (e.g., "5 failed, 120 passed in 45s")
        if line.startswith("=") and ("passed" in line or "failed" in line or "error" in line):
            kept.append(line)
            continue

        # Keep collection/setup errors
        if "CollectionError" in line or "ImportError" in line:
            kept.append(line)
            continue

    result = "\n".join(kept)
    if len(result) > cap:
        # Still too large — fall back to generic tail truncation.
        # Use the already-decoded text to avoid re-decoding raw.
        dropped = len(text) - cap
        marker = f"…<truncated {dropped} bytes of head>\n"
        return marker + text[-cap:], True

    # Prepend a marker if we dropped content
    dropped = len(text) - len(result)
    if dropped > 0:
        marker = f"…<{dropped} chars of passing output trimmed>\n"
        result = marker + result

    return result, dropped > 0


# Regex for "short test summary info" FAILED lines.
# Format: FAILED path/test.py::TestClass::test_name - ErrorType: message
_SUMMARY_FAILED_RE = re.compile(
    r"^FAILED\s+(\S+)\s*-\s*(\w+(?:Error|Exception|Warning|Failure)?:?\s*.*)$",
    re.MULTILINE,
)
# Regex for the final pytest summary line counts.
_SUMMARY_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|error)")


def _extract_test_failures(output: str) -> dict[str, Any] | None:
    """Parse pytest output into a structured test summary.

    Returns a dict with keys ``failures``, ``passed``, ``failed``, ``errors``
    or *None* if the output doesn't look like pytest.
    """
    if not _looks_like_pytest(output):
        return None

    failures: list[dict[str, str]] = []

    # Strategy 1: Parse "short test summary info" FAILED lines (most reliable).
    for m in _SUMMARY_FAILED_RE.finditer(output):
        test_name = m.group(1)
        error_msg = m.group(2).strip()
        # Cap error message to keep nudge messages concise.
        if len(error_msg) > 120:
            error_msg = error_msg[:117] + "..."
        failures.append({"test": test_name, "error": error_msg})

    # Strategy 2 fallback: Parse FAILURES section headers if no summary lines.
    if not failures:
        for line in output.splitlines():
            stripped = line.strip()
            if stripped.startswith("_") and stripped.endswith("_") and len(stripped) > 4:
                # Extract test name from "_____ test_name _____"
                test_name = stripped.strip("_ ").strip()
                if test_name:
                    failures.append({"test": test_name, "error": ""})

    # Parse counts from the final summary line.
    passed = 0
    failed = 0
    errors = 0
    for m in _SUMMARY_COUNT_RE.finditer(output):
        count = int(m.group(1))
        kind = m.group(2)
        if kind == "passed":
            passed = count
        elif kind == "failed":
            failed = count
        elif kind == "error":
            errors = count

    # If we found no counts and no failures, not useful.
    if passed == 0 and failed == 0 and errors == 0 and not failures:
        return None

    return {
        "failures": failures[:10],  # Cap at 10 to keep messages manageable
        "passed": passed,
        "failed": failed,
        "errors": errors,
    }


def _docker_available() -> bool:
    return shutil.which("docker") is not None
 
 

# `cd /repo &&` prefixes and `| head -N` tails vary while the underlying query
# does not, so a model can loop forever without ever repeating a command
# byte-for-byte. Normalizing both is what lets repeat detection see the loop.
_CD_PREFIX_RE = re.compile(r"^\s*cd\s+[^\s;&|]+\s*&&\s*")
_HEAD_TAIL_RE = re.compile(r"\s*\|\s*head(\s+-n)?\s*-?\d*\s*$")


def _command_key(command: str) -> str:
    """Collapse cosmetic variation so equivalent commands hash alike."""
    c = command.strip()
    prev = None
    while prev != c:
        prev = c
        c = _CD_PREFIX_RE.sub("", c)
        c = _HEAD_TAIL_RE.sub("", c)
    return " ".join(c.split())


# Identical results tolerated before run_command starts pushing back.
_ECHO_WARN_AT = 2
_ECHO_REFUSE_AT = 4

async def _run_command(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    command = args.get("command")
    if not isinstance(command, str):
        return ToolResult(False, error="`command` is required (string)")
    timeout = float(args.get("timeout") or DEFAULT_TIMEOUT)
    raw_cwd = args.get("cwd")
    if raw_cwd and isinstance(raw_cwd, str):
        from squishy.tools.fs import _safe_resolve
        cwd, cwd_err = _safe_resolve(raw_cwd, ctx.working_dir)
        if cwd_err:
            return ToolResult(False, error=cwd_err)
    else:
        cwd = ctx.working_dir
 
    sandboxed = ctx.use_sandbox and _docker_available()

    if sandboxed:
        exec_args = [
            "docker", "run", "--rm",
            "-v", f"{ctx.working_dir}:/work",
            "-w", "/work",
            "--network=none",
            ctx.sandbox_image,
            "sh", "-c", command,
        ]
        exec_cwd = ctx.working_dir
        exec_env = {k: v for k, v in os.environ.items() if k in SANDBOX_ALLOWED_ENV}
    else:
        exec_args = ["sh", "-c", command]
        exec_cwd = cwd
        # Merge per-instance extra_env (e.g. PYTHONUSERBASE) if set,
        # otherwise inherit parent environment naturally.
        if ctx.extra_env:
            exec_env = {**os.environ, **ctx.extra_env}
        else:
            exec_env = None

    try:
        proc = await asyncio.create_subprocess_exec(
            *exec_args,
            cwd=exec_cwd,
            env=exec_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as e:
        return ToolResult(False, error=str(e))

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return ToolResult(False, error=f"command timed out after {timeout}s")

    hint = ""
    if sandboxed and proc.returncode == 127:
        hint = (
            " (command not found in sandbox — "
            "try --no-sandbox or install the tool in the sandbox image)"
        )

    # Use smart pytest truncation when output looks like pytest.
    # Bench mode uses a tighter cap to reduce token waste.
    stdout_cap = 6000 if ctx.permission_mode == "bench" else OUTPUT_CAP_STDOUT
    stdout_decoded = stdout_b.decode("utf-8", errors="replace")
    test_summary = None
    if _looks_like_pytest(stdout_decoded):
        stdout_text, stdout_truncated = _smart_cap_pytest(stdout_b, stdout_cap)
        test_summary = _extract_test_failures(stdout_decoded)
    else:
        stdout_text, stdout_truncated = _cap_output(stdout_b, stdout_cap)
    stderr_text, stderr_truncated = _cap_output(stderr_b, OUTPUT_CAP_STDERR - len(hint))
    stderr_text = stderr_text + hint

    exit_code = proc.returncode  # always set after communicate()
    success = exit_code == 0
    data: dict[str, Any] = {
        "command": command,
        "exit_code": exit_code,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "sandboxed": sandboxed,
        "truncated": stdout_truncated or stderr_truncated,
    }
    if test_summary:
        data["test_summary"] = test_summary
    if data["truncated"]:
        full = stdout_b + (b"\n--- stderr ---\n" + stderr_b if stderr_b else b"")
        path = ctx.output_spill.save(full)
        if path:
            data["full_output"] = path
            data["full_output_note"] = (
                "Output was cut. All of it is in `full_output`: search it with "
                "search_files or grep, or read_file it, instead of rerunning."
            )
    # Escape brackets so Rich does not swallow the sandbox tag
    _esc = "\\"
    display = f"exit={exit_code}" + (f" {_esc}[sandbox]" if sandboxed else "")
    if success:
        # Loop detection for the shell. The file tools break read loops with
        # their cache and refusal ladder; a shell-only profile has none of
        # that, and a repeated `grep` succeeds forever. Observed live: 27
        # commands, most of them the same grep, right file located at turn 13,
        # no edit ever made.
        echo_key = f"{_command_key(command)}\x00{hashlib.blake2b(stdout_text.encode('utf-8', 'replace'), digest_size=8).hexdigest()}"
        echoes = ctx.command_echoes.get(echo_key, 0) + 1
        ctx.command_echoes[echo_key] = echoes
        if echoes >= _ECHO_REFUSE_AT:
            return ToolResult(
                False,
                data=data,
                error=(
                    f"Refused: this command has returned the same output "
                    f"{echoes} times. You already have this information — act "
                    f"on it. Edit the file you identified, then check "
                    f"`git diff`."
                ),
                display=display,
            )
        if echoes >= _ECHO_WARN_AT:
            data["note"] = (
                f"You have run this command {echoes} times with identical "
                f"output. Use what you have rather than looking again."
            )
        return ToolResult(True, data=data, display=display)
    # Non-zero exit: report failure so the model can't mistake a crashing
    # command for success. stdout/stderr remain in `data` so it can diagnose.
    err_tail = (stderr_text.strip() or stdout_text.strip())[-400:]
    return ToolResult(
        False,
        data=data,
        error=(
            f"command exited {exit_code}: {err_tail}" if err_tail else f"command exited {exit_code}"
        ),
        display=display,
    )
 
 
run_command = Tool(
    name="run_command",
    description=(
        "Run a shell command and return its stdout, stderr, and exit code. "
        "Use it to run tests, inspect the tree, and search — it covers "
        "anything without a dedicated tool."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    "Command to run. Already executes in the working directory, "
                    "so no leading `cd` is needed."
                ),
            },
            "timeout": {
                "type": "integer", "default": DEFAULT_TIMEOUT,
                "description": "Seconds to allow before the command is killed.",
            },
            "cwd": {
                "type": "string",
                "description": "Subdirectory to run in, relative to the working directory.",
            },
        },
        "required": ["command"],
    },
    run=_run_command,
)
 
SHELL_TOOLS: list[Tool] = [run_command]