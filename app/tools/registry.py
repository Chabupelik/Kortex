from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolContext:
    user_id: int


@dataclass(slots=True)
class ToolDefinition:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[ToolContext, Any], Awaitable[Any]]


def _strip_schema_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            key: _strip_schema_titles(value)
            for key, value in node.items()
            if key != "title"
        }
    if isinstance(node, list):
        return [_strip_schema_titles(item) for item in node]
    return node


class ToolRegistry:
    def __init__(self, max_result_chars: int = 2800) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._max_result_chars = max(200, max_result_chars)

    def register(
        self,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        handler: Callable[[ToolContext, Any], Awaitable[Any]],
    ) -> None:
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            args_schema=args_schema,
            handler=handler,
        )

    @property
    def has_tools(self) -> bool:
        return bool(self._tools)

    def openai_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            raw_params = _strip_schema_titles(tool.args_schema.model_json_schema())
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": raw_params,
                    },
                }
            )
        return schemas

    async def execute(
        self,
        name: str,
        raw_arguments: str,
        context: ToolContext,
    ) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps(
                {"status": "error", "error": f"Unknown tool: {name}"},
                ensure_ascii=False,
            )

        try:
            args = tool.args_schema.model_validate_json(raw_arguments or "{}")
        except ValidationError as exc:
            return self._truncate(
                json.dumps(
                    {"status": "validation_error", "error": str(exc)},
                    ensure_ascii=False,
                )
            )

        try:
            result = await tool.handler(context, args)
        except Exception as exc:
            logger.exception("Tool '%s' execution failed", name)
            return self._truncate(
                json.dumps(
                    {"status": "error", "error": str(exc)},
                    ensure_ascii=False,
                )
            )

        if isinstance(result, str):
            serialized = result
        else:
            serialized = json.dumps(result, ensure_ascii=False, default=str)
        return self._truncate(serialized)

    def _truncate(self, text: str) -> str:
        if len(text) <= self._max_result_chars:
            return text
        return f"{text[: self._max_result_chars].rstrip()}...[truncated]"
