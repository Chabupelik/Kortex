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


class UpdateMemoryArgs(BaseModel):
    memory_id: int = Field(description="ID of existing memory to update")
    content: str = Field(description="Corrected or updated fact text")
    category: str | None = Field(default=None, description="Optional updated category")
    tags: list[str] | None = Field(default=None, description="Optional updated tags")


class DeleteMemoryArgs(BaseModel):
    memory_id: int = Field(description="ID of memory to delete")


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

    async def _update_memory(
        ctx: ToolContext,
        args: UpdateMemoryArgs,
    ) -> dict[str, Any]:
        entry = await memory_service.update_memory(
            user_id=ctx.user_id,
            memory_id=args.memory_id,
            content=args.content,
            category=args.category,
            tags=args.tags,
        )
        if entry is None:
            return {"status": "not_found", "id": args.memory_id}
        return {
            "status": "updated",
            "id": entry.id,
            "content": entry.content,
            "category": entry.category,
            "tags": entry.tags,
        }

    async def _delete_memory(
        ctx: ToolContext,
        args: DeleteMemoryArgs,
    ) -> dict[str, Any]:
        deleted = await memory_service.delete_memory(
            user_id=ctx.user_id,
            memory_id=args.memory_id,
        )
        return {"status": "deleted" if deleted else "not_found", "id": args.memory_id}

    registry.register(
        name="save_memory",
        description=(
            "Save new personal facts, user habits, preferences, setup, projects, "
            "code snippets, or ideas. Clean obvious keyboard typos in names/words "
            "and write full terms instead of shorthand when saving. To fix or replace "
            "an existing memory, prefer update_memory instead of duplicating."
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
    registry.register(
        name="update_memory",
        description=(
            "Update an existing long-term memory entry by ID when fixing a typo, "
            "correcting an error, or refreshing an outdated fact."
        ),
        args_schema=UpdateMemoryArgs,
        handler=_update_memory,
    )
    registry.register(
        name="delete_memory",
        description="Delete an obsolete, wrong, or duplicate memory entry by ID.",
        args_schema=DeleteMemoryArgs,
        handler=_delete_memory,
    )
