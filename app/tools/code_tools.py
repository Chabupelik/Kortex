from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.services.code_runner_service import CodeRunnerService
from app.tools.registry import ToolContext, ToolRegistry


class RunPythonArgs(BaseModel):
    code: str = Field(description="Python snippet printing output to stdout")


def register_code_tools(
    registry: ToolRegistry,
    code_runner: CodeRunnerService,
) -> None:
    async def _run_python(
        ctx: ToolContext,
        args: RunPythonArgs,
    ) -> dict[str, Any]:
        _ = ctx
        return await code_runner.run(args.code)

    registry.register(
        name="run_python",
        description="Run isolated Python for exact math, dates, or parsing.",
        args_schema=RunPythonArgs,
        handler=_run_python,
        domain="python",
    )
