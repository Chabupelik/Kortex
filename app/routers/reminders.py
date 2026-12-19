from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command

from app.filters import HasUserFilter
from app.services.reminder_service import ReminderService
from app.utils.formatters import format_reminders_list

router = Router(name="reminders_commands")
router.message.filter(HasUserFilter())


@router.message(Command("reminders"))
@flags.skip_typing
async def reminders_command(
    message: types.Message,
    user: types.User,
    reminder_service: ReminderService,
) -> None:
    reminders = await reminder_service.list_reminders(user.id)
    await message.answer(format_reminders_list(reminders, reminder_service.to_local))
