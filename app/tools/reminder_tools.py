from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.reminder_service import ReminderService
from app.tools.registry import ToolContext, ToolRegistry


class SetReminderArgs(BaseModel):
    text: str = Field(description="Reminder text")
    run_at: str | None = Field(
        default=None, description="ISO datetime in user's local timezone"
    )
    repeat_cron: str | None = Field(
        default=None, description="Optional 5-field cron expression"
    )


class ManageRemindersArgs(BaseModel):
    action: Literal["list", "cancel"] = Field(description="Action to perform")
    reminder_id: int | None = Field(default=None, description="Reminder ID for cancel")


def register_reminder_tools(
    registry: ToolRegistry,
    reminder_service: ReminderService,
) -> None:
    async def _set_reminder(
        ctx: ToolContext,
        args: SetReminderArgs,
    ) -> dict[str, Any]:
        reminder = await reminder_service.create_reminder(
            user_id=ctx.user_id,
            text=args.text,
            run_at=args.run_at,
            repeat_cron=args.repeat_cron,
        )
        return {
            "status": "scheduled",
            "id": reminder.id,
            "run_at": reminder.run_at.isoformat(),
            "repeat_cron": reminder.repeat_cron,
        }

    async def _manage_reminders(
        ctx: ToolContext,
        args: ManageRemindersArgs,
    ) -> dict[str, Any]:
        if args.action == "list":
            items = await reminder_service.list_reminders(user_id=ctx.user_id)
            return {
                "status": "ok",
                "reminders": [
                    {
                        "id": r.id,
                        "text": r.text,
                        "run_at": r.run_at.isoformat(),
                        "repeat_cron": r.repeat_cron,
                    }
                    for r in items
                ],
            }

        if args.reminder_id is None:
            return {"status": "error", "error": "reminder_id is required"}

        cancelled = await reminder_service.cancel_reminder(
            user_id=ctx.user_id,
            reminder_id=args.reminder_id,
        )
        return {
            "status": "cancelled" if cancelled else "not_found",
            "id": args.reminder_id,
        }

    registry.register(
        name="set_reminder",
        description="Schedule a one-time or recurring cron reminder.",
        args_schema=SetReminderArgs,
        handler=_set_reminder,
    )
    registry.register(
        name="manage_reminders",
        description="List active reminders or cancel a reminder by ID.",
        args_schema=ManageRemindersArgs,
        handler=_manage_reminders,
    )
