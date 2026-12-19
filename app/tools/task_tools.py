from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.task_service import TaskService
from app.tools.registry import ToolContext, ToolRegistry


class ManageTasksArgs(BaseModel):
    action: Literal["add", "list", "update", "complete", "delete"]
    title: str | None = Field(default=None, description="Task title (add/update)")
    titles: list[str] | None = Field(
        default=None,
        description=(
            "Multiple task titles to add in one batch (preferred when adding 2+ tasks)"
        ),
    )
    project: str | None = Field(default=None, description="Project name")
    deadline: str | None = Field(default=None, description="ISO datetime")
    task_id: int | None = Field(default=None, description="Task ID")
    task_ids: list[int] | None = Field(
        default=None,
        description="Multiple task IDs to complete or delete in one batch",
    )
    status: Literal["pending", "done", "all"] = Field(
        default="pending", description="Filter for list"
    )


def register_task_tools(
    registry: ToolRegistry,
    task_service: TaskService,
) -> None:
    async def _manage_tasks(
        ctx: ToolContext,
        args: ManageTasksArgs,
    ) -> dict[str, Any]:
        if args.action == "add":
            batch_titles: list[str] = []
            if args.titles:
                for raw in args.titles:
                    cleaned = raw.strip()
                    if cleaned:
                        batch_titles.append(cleaned)
            if args.title and args.title.strip():
                single_title = args.title.strip()
                if single_title not in batch_titles:
                    batch_titles.append(single_title)
            if not batch_titles:
                return {
                    "status": "error",
                    "error": "title or titles is required for add",
                }
            if len(batch_titles) == 1 and args.titles is None:
                task = await task_service.add_task(
                    user_id=ctx.user_id,
                    title=batch_titles[0],
                    project=args.project,
                    deadline=args.deadline,
                )
                return {
                    "status": "created",
                    "id": task.id,
                    "title": task.title,
                    "project": task.project,
                    "deadline": task.deadline.isoformat() if task.deadline else None,
                }
            created_tasks = await task_service.add_tasks(
                user_id=ctx.user_id,
                titles=batch_titles,
                project=args.project,
                deadline=args.deadline,
            )
            return {
                "status": "created",
                "count": len(created_tasks),
                "tasks": [
                    {
                        "id": t.id,
                        "title": t.title,
                        "project": t.project,
                        "deadline": t.deadline.isoformat() if t.deadline else None,
                    }
                    for t in created_tasks
                ],
            }

        if args.action == "list":
            tasks = await task_service.list_tasks(
                user_id=ctx.user_id,
                project=args.project,
                status=args.status,
            )
            note_counts = await task_service.count_notes_for_tasks(
                ctx.user_id,
                [t.id for t in tasks],
            )
            return {
                "status": "ok",
                "tasks": [
                    {
                        "id": t.id,
                        "title": t.title,
                        "project": t.project,
                        "status": t.status,
                        "notes_count": note_counts.get(t.id, 0),
                        "deadline": t.deadline.isoformat() if t.deadline else None,
                    }
                    for t in tasks
                ],
            }

        if args.action == "update":
            if args.task_id is None:
                return {"status": "error", "error": "task_id is required"}
            if args.title is None and args.project is None and args.deadline is None:
                return {
                    "status": "error",
                    "error": "title, project, or deadline is required for update",
                }
            task_or_none = await task_service.update_task(
                user_id=ctx.user_id,
                task_id=args.task_id,
                title=args.title,
                project=args.project,
                deadline=args.deadline,
            )
            if task_or_none is None:
                return {"status": "not_found", "task_id": args.task_id}
            return {
                "status": "updated",
                "id": task_or_none.id,
                "title": task_or_none.title,
                "project": task_or_none.project,
                "deadline": (
                    task_or_none.deadline.isoformat() if task_or_none.deadline else None
                ),
            }

        target_ids: list[int] = []
        if args.task_ids:
            target_ids.extend(args.task_ids)
        if args.task_id is not None and args.task_id not in target_ids:
            target_ids.append(args.task_id)
        if not target_ids:
            return {"status": "error", "error": "task_id or task_ids is required"}

        if args.action == "complete":
            if len(target_ids) == 1 and args.task_ids is None:
                task_or_none = await task_service.complete_task(
                    user_id=ctx.user_id, task_id=target_ids[0]
                )
                if task_or_none is None:
                    return {"status": "not_found", "task_id": target_ids[0]}
                return {"status": "completed", "id": task_or_none.id}
            completed_ids, not_found_ids = await task_service.complete_tasks(
                user_id=ctx.user_id,
                task_ids=target_ids,
            )
            return {
                "status": "completed" if completed_ids else "not_found",
                "completed_ids": completed_ids,
                "not_found_ids": not_found_ids,
            }

        if len(target_ids) == 1 and args.task_ids is None:
            deleted = await task_service.delete_task(
                user_id=ctx.user_id, task_id=target_ids[0]
            )
            return {
                "status": "deleted" if deleted else "not_found",
                "id": target_ids[0],
            }
        deleted_ids, not_found_ids = await task_service.delete_tasks(
            user_id=ctx.user_id,
            task_ids=target_ids,
        )
        return {
            "status": "deleted" if deleted_ids else "not_found",
            "deleted_ids": deleted_ids,
            "not_found_ids": not_found_ids,
        }

    registry.register(
        name="manage_tasks",
        description=(
            "Add, list, update, complete, or delete actionable to-do tasks (things to do/finish). "
            "When adding, completing, or deleting 2+ tasks at once, ALWAYS pass titles=[...] or "
            "task_ids=[...] in ONE batch call instead of calling this tool in a loop. "
            "Use action='update' to rename or edit a task by task_id instead of deleting and recreating. "
            "Do NOT use for ideas or notes."
        ),
        args_schema=ManageTasksArgs,
        handler=_manage_tasks,
        domain="tasks",
    )
