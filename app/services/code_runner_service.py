from __future__ import annotations

import asyncio
import contextlib
import math
import sys
import tempfile
from collections.abc import Callable
from typing import Any

_SANDBOX_MEMORY_BYTES = 512 * 1024 * 1024
_SANDBOX_FILE_BYTES = 1024 * 1024


def _build_preexec_fn(timeout_seconds: float) -> Callable[[], None] | None:
    if sys.platform != "linux":
        return None

    cpu_limit = max(1, math.ceil(timeout_seconds) + 1)

    def _limit_resources() -> None:
        import resource

        def _cap(res_id: int, limit: int) -> None:
            _, hard = resource.getrlimit(res_id)
            target = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            resource.setrlimit(res_id, (target, hard))

        _cap(resource.RLIMIT_AS, _SANDBOX_MEMORY_BYTES)
        _cap(resource.RLIMIT_CPU, cpu_limit)
        _cap(resource.RLIMIT_FSIZE, _SANDBOX_FILE_BYTES)

    return _limit_resources


class CodeRunnerService:
    def __init__(
        self,
        timeout_seconds: float = 5.0,
        max_output_chars: int = 2400,
    ) -> None:
        self._timeout = max(0.5, timeout_seconds)
        self._max_output_chars = max(200, max_output_chars)
        self._preexec_fn = _build_preexec_fn(self._timeout)

    def _trim(self, text: str) -> str:
        cleaned = text.strip()
        if len(cleaned) <= self._max_output_chars:
            return cleaned
        return f"{cleaned[: self._max_output_chars].rstrip()}…[truncated]"

    async def run(self, code: str) -> dict[str, Any]:
        cleaned = code.strip()
        if not cleaned:
            return {"status": "error", "error": "Code cannot be empty"}

        with tempfile.TemporaryDirectory(prefix="kortex_py_") as sandbox_dir:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "-c",
                cleaned,
                cwd=sandbox_dir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={
                    "PYTHONIOENCODING": "utf-8",
                    "PYTHONUNBUFFERED": "1",
                    "MALLOC_ARENA_MAX": "2",
                },
                preexec_fn=self._preexec_fn,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=self._timeout,
                )
            except TimeoutError:
                proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
                return {
                    "status": "timeout",
                    "error": f"Execution exceeded {self._timeout:.1f}s limit",
                }

        stdout = self._trim(stdout_b.decode("utf-8", errors="replace"))
        stderr = self._trim(stderr_b.decode("utf-8", errors="replace"))
        return {
            "status": "ok" if proc.returncode == 0 else "error",
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
