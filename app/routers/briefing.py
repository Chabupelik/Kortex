from __future__ import annotations

from aiogram import Router, types
from aiogram.filters import Command

from app.filters import HasUserFilter
from app.services.briefing_service import BriefingService
from app.utils.telegram import send_manual_briefing

router = Router(name="briefing_commands")
router.message.filter(HasUserFilter())


@router.message(Command("briefing", "digest"))
async def briefing_command(
    message: types.Message,
    user: types.User,
    briefing_service: BriefingService,
) -> None:
    await send_manual_briefing(message, user.id, briefing_service)
