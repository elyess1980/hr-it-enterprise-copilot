"""Code execution sandbox (owned by the Code Agent).

Layers of defense, from outermost to innermost:
1. Static validation (AST): import allow-list, no dunder access, no eval/exec/open/getattr...
2. Separate interpreter process: isolated mode (-I), empty environment (no secrets), temp cwd,
   wall-clock timeout, capped output.
3. OS resource limits inside the child: CPU time, address space, file size, open files.
4. Runtime audit hook: blocks sockets, process spawning, and file writes.
5. Network namespace via ``unshare --net`` when the host allows it (true no-network).

Honest limitation: layers 1-4 are best-effort and cannot replace OS-level isolation. For
production, run the API container with no outbound access for this tool, or set
SANDBOX_REQUIRE_NETNS=true so the tool refuses to run unless a network namespace is available.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import structlog
from langchain_core.tools import tool

log = structlog.get_logger(__name__)

MAX_CODE_CHARS = 4000
TIMEOUT_SECONDS = float(os.getenv("SANDBOX_TIMEOUT_SECONDS", "5"))
MEMORY_LIMIT_BYTES = int(os.getenv("SANDBOX_MEMORY_MB", "256")) * 1024 * 1024
MAX_OUTPUT_BYTES = 16_384
REQUIRE_NETNS = os.getenv("SANDBOX_REQUIRE_NETNS", "false").lower() == "true"

ALLOWED_IMPORTS = frozenset(
    {
        "math", "statistics", "datetime", "calendar", "decimal", "fractions", "json", "re",
        "collections", "itertools", "functools", "operator", "string", "textwrap", "heapq",
        "bisect", "random", "typing",
    }
)  # fmt: skip

FORBIDDEN_NAMES = frozenset(
    {
        "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars",
        "getattr", "setattr", "delattr", "breakpoint", "input", "help", "memoryview",
    }
)  # fmt: skip


class SandboxViolation(ValueError):
    """The submitted code is not allowed to run (safe to show to the LLM)."""


class SandboxUnavailable(RuntimeError):
    """The sandbox cannot run safely in this environment."""


def validate_code(code: str) -> None:
    """Static checks run before anything is executed."""
    if not code.strip():
        raise SandboxViolation("No code provided.")
    if len(code) > MAX_CODE_CHARS:
        raise SandboxViolation(f"Code is too long (max {MAX_CODE_CHARS} characters).")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxViolation(f"Syntax error: {exc.msg} (line {exc.lineno})") from exc

    def check_import(module: str) -> None:
        root = module.split(".")[0]
        if root not in ALLOWED_IMPORTS:
            raise SandboxViolation(
                f"Import of '{root}' is not allowed. Allowed modules: {sorted(ALLOWED_IMPORTS)}"
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check_import(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise SandboxViolation("Relative imports are not allowed.")
            check_import(node.module or "")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id != "__name__"):
                raise SandboxViolation(f"Use of '{node.id}' is not allowed.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxViolation(f"Access to '{node.attr}' is not allowed.")


# Runs inside the child process: set limits, install the audit hook, then execute the code.
_BOOTSTRAP = r"""
import os
import resource
import sys

cpu_seconds = int(sys.argv[1])
memory_bytes = int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

BLOCKED = (
    "socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
    "os.fork", "os.forkpty", "os.kill", "os.killpg", "os.remove", "os.rename", "os.mkdir",
    "os.rmdir", "os.chmod", "os.chown", "os.symlink", "os.link", "os.truncate",
    "shutil.", "ctypes.", "ftplib.", "smtplib.", "http.client", "urllib.Request",
    "pty.", "webbrowser.", "sqlite3.", "multiprocessing.", "signal.",
)
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def audit(event, args):
    if event.startswith(BLOCKED):
        raise RuntimeError("sandbox: blocked operation " + event)
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
            raise RuntimeError("sandbox: file writes are not allowed")
        if isinstance(flags, int) and flags & WRITE_FLAGS:
            raise RuntimeError("sandbox: file writes are not allowed")


source = sys.stdin.read()
program = compile(source, "<sandbox>", "exec")
sys.addaudithook(audit)
exec(program, {"__name__": "__main__"})
"""

_SAFE_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    output_truncated: bool
    network_isolation: str
    duration_ms: int


@lru_cache(maxsize=1)
def _netns_prefix() -> tuple[str, ...]:
    """Return an ``unshare`` command prefix if unprivileged network namespaces work."""
    exe = shutil.which("unshare")
    if not exe:
        return ()
    probe = [exe, "--net", "--map-root-user", "true"]
    try:
        result = subprocess.run(probe, capture_output=True, timeout=3, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return ()
    return (exe, "--net", "--map-root-user") if result.returncode == 0 else ()


async def _read_capped(stream: asyncio.StreamReader | None, limit: int) -> tuple[bytes, bool]:
    """Read a stream, keeping at most ``limit`` bytes but draining the rest."""
    if stream is None:
        return b"", False
    buffer = bytearray()
    truncated = False
    while chunk := await stream.read(4096):
        room = limit - len(buffer)
        if room > 0:
            buffer.extend(chunk[:room])
        if len(chunk) > room:
            truncated = True
    return bytes(buffer), truncated


async def execute_python(code: str) -> SandboxResult:
    """Validate and run ``code`` in the sandbox (testable core of the tool)."""
    validate_code(code)
    if sys.platform == "win32":  # needs the POSIX `resource` module; run the API in Linux/Docker
        raise SandboxUnavailable("The sandbox requires a POSIX host (Linux/macOS/Docker).")
    prefix = await asyncio.to_thread(_netns_prefix)
    if REQUIRE_NETNS and not prefix:
        raise SandboxUnavailable("Network isolation is required but not available on this host.")

    cpu_limit = int(TIMEOUT_SECONDS) + 1
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="sandbox_") as workdir:
        proc = await asyncio.create_subprocess_exec(  # noqa: S603
            *prefix,
            sys.executable, "-I", "-B", "-X", "utf8", "-c", _BOOTSTRAP,
            str(cpu_limit), str(MEMORY_LIMIT_BYTES),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
            env=_SAFE_ENV,
        )  # fmt: skip
        out_task = asyncio.create_task(_read_capped(proc.stdout, MAX_OUTPUT_BYTES))
        err_task = asyncio.create_task(_read_capped(proc.stderr, MAX_OUTPUT_BYTES))

        if proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                proc.stdin.write(code.encode("utf-8"))
                await proc.stdin.drain()
                proc.stdin.close()

        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), timeout=TIMEOUT_SECONDS)
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()

        (stdout, out_trunc), (stderr, err_trunc) = await asyncio.gather(out_task, err_task)

    return SandboxResult(
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
        exit_code=proc.returncode,
        timed_out=timed_out,
        output_truncated=out_trunc or err_trunc,
        network_isolation="network-namespace" if prefix else "audit-hook-only",
        duration_ms=int((time.monotonic() - started) * 1000),
    )


@tool
async def run_python_sandbox(code: str) -> dict[str, Any]:
    """Run a short, self-contained Python snippet for arithmetic or date calculations.

    No network, no files, no external packages. Allowed imports: math, statistics, datetime,
    calendar, decimal, fractions, json, re, collections, itertools, functools, operator,
    string, textwrap, heapq, bisect, random, typing. Use print() to output results. Put any
    input numbers directly into the code as literals. Limits: ~5 seconds, 256 MB.

    Args:
        code: The Python source code to run.
    """
    try:
        result = await execute_python(code)
    except SandboxViolation as exc:
        return {"error": str(exc)}
    except SandboxUnavailable as exc:
        log.error("sandbox.unavailable", error=str(exc))
        return {"error": "The code sandbox is not available right now."}
    except Exception:
        log.exception("sandbox.failure")
        return {"error": "The code sandbox failed unexpectedly."}
    return asdict(result)