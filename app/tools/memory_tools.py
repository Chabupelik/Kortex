from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.services.memory_service import MemoryService
from app.tools.registry import ToolContext, ToolRegistry


class SaveMemoryArgs(BaseModel):
    content: str = Field(description="Fact, note, or idea to store")
    category: str = Field(default="general", description="Short category or project")
    tags: list[str] = Field(default_factory=list, description="Optional short tags")


class SearchMemoryArgs(BaseModel):
    query: str = Field(description="Semantic/keyword search query")
    limit: int = Field(default=5, ge=1, le=10, description="Max matches")


def register_memory_tools(
    registry: ToolRegistry,
    memory_service: MemoryService,
) -> None:
    async def _save_memory(
        ctx: ToolContext,
        args: SaveMemoryArgs,
    ) -> dict[str, Any]:
        entry = await memory_service.save_memory(
            user_id=ctx.user_id,
            content=args.content,
            category=args.category,
            tags=args.tags,
        )
        return {
            "status": "saved",
            "id": entry.id,
            "category": entry.category,
            "tags": entry.tags,
        }

    async def _search_memory(
        ctx: ToolContext,
        args: SearchMemoryArgs,
    ) -> dict[str, Any]:
        hits = await memory_service.search_memories(
            user_id=ctx.user_id,
            query=args.query,
            limit=args.limit,
        )
        return {
            "status": "ok",
            "matches": [
                {
                    "id": hit.id,
                    "category": hit.category,
                    "tags": hit.tags,
                    "date": hit.created_at,
                    "score": hit.score,
                    "content": hit.content,
                }
                for hit in hits
            ],
        }

    registry.register(
        name="save_memory",
        description=(
            "Always save personal facts, user habits, preferences, setup, projects, "
            "code snippets, or ideas via this tool. Never store tasks, reminders, or "
            "trivial questions."
        ),
        args_schema=SaveMemoryArgs,
        handler=_save_memory,
    )
    registry.register(
        name="search_memory",
        description="Search saved notes, facts, and project context in long-term memory.",
        args_schema=SearchMemoryArgs,
        handler=_search_memory,
    )
