from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.note_service import NoteService
from app.tools.registry import ToolContext, ToolRegistry


class ManageNotesArgs(BaseModel):
    action: Literal["add", "list", "get", "update", "delete"]
    title: str | None = Field(
        default=None,
        description="Concise note title (3-8 words) summarized by AI (required for add)",
    )
    content: str | None = Field(
        default=None,
        description=(
            "Concise distilled note body (3-6 short bullets, ~250-600 chars) preserving "
            "key technical details/commands/code; do NOT copy raw dialogs or screenshots "
            "verbatim unless explicitly asked (required for add)"
        ),
    )
    category: str | None = Field(
        default=None,
        description="Optional short category/tag (e.g. идея, разработка, проект)",
    )
    query: str | None = Field(
        default=None,
        description="Optional search substring for list",
    )
    note_id: int | None = Field(
        default=None,
        description="Note ID for get/update/delete",
    )


def register_note_tools(
    registry: ToolRegistry,
    note_service: NoteService,
) -> None:
    async def _manage_notes(
        ctx: ToolContext,
        args: ManageNotesArgs,
    ) -> dict[str, Any]:
        if args.action == "add":
            if not args.title or not args.title.strip():
                return {"status": "error", "error": "title is required for add"}
            if not args.content or not args.content.strip():
                return {"status": "error", "error": "content is required for add"}
            note = await note_service.add_note(
                user_id=ctx.user_id,
                title=args.title,
                content=args.content,
                category=args.category,
            )
            return {
                "status": "created",
                "id": note.id,
                "title": note.title,
                "content": note.content,
                "category": note.category,
            }

        if args.action == "list":
            notes = await note_service.list_notes(
                user_id=ctx.user_id,
                category=args.category,
                query=args.query,
            )
            return {
                "status": "ok",
                "notes": [
                    {
                        "id": n.id,
                        "title": n.title,
                        "content": n.content,
                        "category": n.category,
                        "updated_at": n.updated_at.isoformat(),
                    }
                    for n in notes
                ],
            }

        if args.note_id is None:
            return {"status": "error", "error": "note_id is required"}

        if args.action == "get":
            note_or_none = await note_service.get_note(
                user_id=ctx.user_id, note_id=args.note_id
            )
            if note_or_none is None:
                return {"status": "not_found", "note_id": args.note_id}
            return {
                "status": "ok",
                "note": {
                    "id": note_or_none.id,
                    "title": note_or_none.title,
                    "content": note_or_none.content,
                    "category": note_or_none.category,
                    "updated_at": note_or_none.updated_at.isoformat(),
                },
            }

        if args.action == "update":
            updated = await note_service.update_note(
                user_id=ctx.user_id,
                note_id=args.note_id,
                title=args.title,
                content=args.content,
                category=args.category,
            )
            if updated is None:
                return {"status": "not_found", "note_id": args.note_id}
            return {
                "status": "updated",
                "id": updated.id,
                "title": updated.title,
                "content": updated.content,
                "category": updated.category,
            }

        deleted = await note_service.delete_note(
            user_id=ctx.user_id, note_id=args.note_id
        )
        return {"status": "deleted" if deleted else "not_found", "id": args.note_id}

    registry.register(
        name="manage_notes",
        description=(
            "Create, list/search, view, update, or delete structured user notes/ideas "
            "(short title + body). Use for ideas, thoughts, snippets, reference notes — "
            "NOT actionable to-do tasks."
        ),
        args_schema=ManageNotesArgs,
        handler=_manage_notes,
        domain="notes",
    )
