from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Collection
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
    domain: str = "general"


def _clean_json_schema(node: Any, in_properties: bool = False) -> Any:
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if not in_properties and key == "title":
                continue
            if not in_properties and key == "default" and value is None:
                continue
            if key == "properties" and isinstance(value, dict):
                cleaned[key] = _clean_json_schema(value, in_properties=True)
            else:
                cleaned[key] = _clean_json_schema(value, in_properties=False)

        if (
            not in_properties
            and "anyOf" in cleaned
            and isinstance(cleaned["anyOf"], list)
        ):
            non_null = [
                opt
                for opt in cleaned["anyOf"]
                if not (isinstance(opt, dict) and opt.get("type") == "null")
            ]
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                cleaned.pop("anyOf")
                cleaned.update(non_null[0])
        return cleaned

    if isinstance(node, list):
        return [_clean_json_schema(item, in_properties=False) for item in node]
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
        domain: str = "general",
    ) -> None:
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            args_schema=args_schema,
            handler=handler,
            domain=domain,
        )

    @property
    def has_tools(self) -> bool:
        return bool(self._tools)

    def domains(self) -> list[str]:
        return list(dict.fromkeys(tool.domain for tool in self._tools.values()))

    def domain_of(self, name: str) -> str | None:
        tool = self._tools.get(name)
        return tool.domain if tool is not None else None

    def describe_domains(self) -> dict[str, list[tuple[str, str]]]:
        grouped: dict[str, list[tuple[str, str]]] = {}
        for tool in self._tools.values():
            grouped.setdefault(tool.domain, []).append((tool.name, tool.description))
        return grouped

    def openai_schemas(
        self,
        domains: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        allowed = set(domains) if domains is not None else None
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            if allowed is not None and tool.domain not in allowed:
                continue
            raw_params = _clean_json_schema(tool.args_schema.model_json_schema())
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
                    {
                        "status": "error",
                        "retryable": False,
                        "error": f"System error (do not retry this tool in this turn): {exc}",
                    },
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
