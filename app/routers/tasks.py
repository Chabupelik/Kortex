from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command

from app.filters import HasUserFilter
from app.services.task_service import TaskService
from app.utils.formatters import format_tasks_list

router = Router(name="tasks_commands")
router.message.filter(HasUserFilter())


@router.message(Command("tasks"))
@flags.skip_typing
async def tasks_command(
    message: types.Message,
    user: types.User,
    task_service: TaskService,
) -> None:
    items = await task_service.list_tasks_with_note_counts(user.id, status="pending")
    await message.answer(format_tasks_list(items, task_service.to_local))
