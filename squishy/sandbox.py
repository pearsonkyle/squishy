"""Isolation for shell commands: bubblewrap, Docker or Podman, or nothing runs.

Every backend gives a command no network, the working directory read-write,
its ``.git`` read-only, and none of the rest of the user's files. ``.git``
matters because git runs programs named in its config, and squishy and the
user both run git outside the sandbox.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable
from functools import cache
from pathlib import Path

from squishy.errors import SandboxUnavailable

DEFAULT_IMAGE = "python:3.11-slim"
# Host env vars that are safe to forward. Everything else (API keys, tokens)
# is dropped so a stray `env` call cannot leak the agent's credentials.
ALLOWED_ENV = ("PATH", "LANG", "LC_ALL", "TERM")
_CONTAINER_ENGINES = ("docker", "podman")
# The parts of the host that bubblewrap shows, read-only. No home directory.
_SYSTEM_PATHS = (
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64",
    "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf",
    "/etc/ld.so.conf.d", "/etc/ssl", "/etc/passwd", "/etc/group",
)


@cache
def _probe(name: str) -> bool:
    """True if ``name`` can start a sandbox, not merely if it is installed.

    A Docker CLI with no daemon, or bubblewrap on a kernel that forbids user
    namespaces, is installed and useless.
    """
    if shutil.which(name) is None:
        return False
    check = (
        [name, "--unshare-all", "--ro-bind", "/", "/", "true"]
        if name == "bwrap"
        else [name, "info"]
    )
    try:
        return subprocess.run(check, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_backend(image: str = DEFAULT_IMAGE) -> str:
    """The first backend that works, or raise :class:`SandboxUnavailable`.

    Asking for a particular image rules out bubblewrap, which has none.
    """
    names = _CONTAINER_ENGINES
    if image == DEFAULT_IMAGE:
        names = ("bwrap", *names)
    for name in names:
        if _probe(name):
            return name
    raise SandboxUnavailable(
        f"sandbox requested but none of {', '.join(names)} works here. Install "
        "bubblewrap (apt install bubblewrap) or start Docker or Podman, or drop "
        "--sandbox to run commands directly on this machine."
    )


def command_argv(
    backend: str,
    command: str,
    root: str | Path,
    cwd: str | Path,
    image: str = DEFAULT_IMAGE,
    scratch_files: Iterable[str] = (),
) -> list[str]:
    """The argv that runs shell ``command`` isolated, starting in ``cwd``.

    ``scratch_files`` are files outside ``root`` that the agent itself wrote
    and the command may read.
    """
    root = Path(root).resolve()
    cwd = Path(cwd).resolve()
    extra = [path for path in sorted(scratch_files) if _is_plain_file(path)]
    if backend == "bwrap":
        return _bwrap_argv(command, root, cwd, extra)
    return _container_argv(backend, command, root, cwd, image, extra)


def _is_plain_file(path: str) -> bool:
    """A symlink could point anywhere on the host, so it is never mounted."""
    return os.path.isfile(path) and not os.path.islink(path)


def _bwrap_argv(command: str, root: Path, cwd: Path, extra: list[str]) -> list[str]:
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
    for path in _SYSTEM_PATHS:
        argv += ["--ro-bind-try", path, path]
    # /tmp comes first so a working directory or scratch file under it lands on top.
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    argv += ["--bind", str(root), str(root)]
    if (root / ".git").exists():
        argv += ["--ro-bind", str(root / ".git"), str(root / ".git")]
    for path in extra:
        argv += ["--ro-bind", path, path]
    argv += ["--clearenv", "--setenv", "HOME", "/tmp"]
    for name in ALLOWED_ENV:
        if name in os.environ:
            argv += ["--setenv", name, os.environ[name]]
    return [*argv, "--chdir", str(cwd), "sh", "-c", command]


def _container_argv(
    engine: str, command: str, root: Path, cwd: Path, image: str, extra: list[str]
) -> list[str]:
    argv = [engine, "run", "--rm", "--network=none", "-v", f"{root}:/work"]
    if (root / ".git").exists():
        argv += ["-v", f"{root / '.git'}:/work/.git:ro"]
    for path in extra:
        argv += ["-v", f"{path}:{path}:ro"]
    inside = Path("/work")
    if cwd.is_relative_to(root):
        inside /= cwd.relative_to(root)
    return [*argv, "-w", inside.as_posix(), image, "sh", "-c", command]
