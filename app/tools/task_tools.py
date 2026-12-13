from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.task_service import TaskService
from app.tools.registry import ToolContext, ToolRegistry


class ManageTasksArgs(BaseModel):
    action: Literal["add", "list", "update", "complete", "delete"]
    title: str | None = Field(default=None, description="Task title (add/update)")
    project: str | None = Field(default=None, description="Project name")
    deadline: str | None = Field(default=None, description="ISO datetime")
    task_id: int | None = Field(default=None, description="Task ID")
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
            if not args.title:
                return {"status": "error", "error": "title is required for add"}
            task = await task_service.add_task(
                user_id=ctx.user_id,
                title=args.title,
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

        if args.task_id is None:
            return {"status": "error", "error": "task_id is required"}

        if args.action == "update":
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

        if args.action == "complete":
            task_or_none = await task_service.complete_task(
                user_id=ctx.user_id, task_id=args.task_id
            )
            if task_or_none is None:
                return {"status": "not_found", "task_id": args.task_id}
            return {"status": "completed", "id": task_or_none.id}

        deleted = await task_service.delete_task(
            user_id=ctx.user_id, task_id=args.task_id
        )
        return {"status": "deleted" if deleted else "not_found", "id": args.task_id}

    registry.register(
        name="manage_tasks",
        description=(
            "Add, list, update, complete, or delete actionable to-do tasks (things to do/finish). "
            "Use action='update' to rename or edit a task by task_id instead of deleting and recreating. "
            "Do NOT use for ideas or notes."
        ),
        args_schema=ManageTasksArgs,
        handler=_manage_tasks,
        domain="tasks",
    )
