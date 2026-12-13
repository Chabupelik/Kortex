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
            "Ultra-concise distilled note (3-5 short one-line bullets, strictly <= 650 "
            "chars total) with key terms/code in backticks; never copy-paste full "
            "screenshots or paragraphs verbatim (required for add)"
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
    task_id: int | None = Field(
        default=None,
        description=(
            "Optional linked task #ID: attach on add, filter by task on list "
            "(0 = unlinked only), or relink on update (0 = unlink)"
        ),
    )
    unlink_task: bool = Field(
        default=False,
        description="Set true in update to detach the note from any linked task",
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
            linked_task_id = (
                args.task_id if (args.task_id and args.task_id > 0) else None
            )
            try:
                note = await note_service.add_note(
                    user_id=ctx.user_id,
                    title=args.title,
                    content=args.content,
                    category=args.category,
                    task_id=linked_task_id,
                )
            except ValueError as exc:
                return {"status": "error", "error": str(exc)}
            return {
                "status": "created",
                "id": note.id,
                "title": note.title,
                "content": note.content,
                "category": note.category,
                "task_id": note.task_id,
            }

        if args.action == "list":
            filter_task_id = (
                args.task_id if (args.task_id and args.task_id > 0) else None
            )
            unlinked_only = args.task_id == 0
            notes = await note_service.list_notes(
                user_id=ctx.user_id,
                category=args.category,
                query=args.query,
                task_id=filter_task_id,
                unlinked_only=unlinked_only,
            )
            return {
                "status": "ok",
                "notes": [
                    {
                        "id": n.id,
                        "title": n.title,
                        "content": n.content,
                        "category": n.category,
                        "task_id": n.task_id,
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
                    "task_id": note_or_none.task_id,
                    "updated_at": note_or_none.updated_at.isoformat(),
                },
            }

        if args.action == "update":
            update_task_id = args.unlink_task or (args.task_id is not None)
            new_task_id = (
                None if (args.unlink_task or args.task_id == 0) else args.task_id
            )
            if (
                args.title is None
                and args.content is None
                and args.category is None
                and not update_task_id
            ):
                return {
                    "status": "error",
                    "error": (
                        "Provide at least one field (title, content, category, "
                        "task_id, or unlink_task) for update"
                    ),
                }
            try:
                updated = await note_service.update_note(
                    user_id=ctx.user_id,
                    note_id=args.note_id,
                    title=args.title,
                    content=args.content,
                    category=args.category,
                    task_id=new_task_id,
                    update_task_id=update_task_id,
                )
            except ValueError as exc:
                return {"status": "error", "error": str(exc)}
            if updated is None:
                return {"status": "not_found", "note_id": args.note_id}
            return {
                "status": "updated",
                "id": updated.id,
                "title": updated.title,
                "content": updated.content,
                "category": updated.category,
                "task_id": updated.task_id,
            }

        deleted = await note_service.delete_note(
            user_id=ctx.user_id, note_id=args.note_id
        )
        return {"status": "deleted" if deleted else "not_found", "id": args.note_id}

    registry.register(
        name="manage_notes",
        description=(
            "Create, list/search, view, update, or delete structured user notes/ideas "
            "(short title + body), optionally linked to a task by task_id, filtered by "
            "task_id, or relinked/unlinked via update. Use for ideas, thoughts, snippets, "
            "reference notes — NOT actionable to-do tasks."
        ),
        args_schema=ManageNotesArgs,
        handler=_manage_notes,
        domain="notes",
    )
