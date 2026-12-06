from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command, CommandStart

router = Router(name="common_commands")


@router.message(CommandStart())
@flags.skip_typing
async def start_command(message: types.Message) -> None:
    """Handle /start command."""
    await message.answer(
        "<b>Kortex</b> на связи.\n"
        "Отправь текстовый запрос или голосовое сообщение — отвечу через LLM.",
    )


@router.message(Command("help"))
@flags.skip_typing
async def help_command(message: types.Message) -> None:
    """Handle /help command."""
    await message.answer(
        "<b>Что уже работает:</b>\n"
        "• Обычные текстовые сообщения к ИИ-ассистенту\n"
        "• Голосовые сообщения (Whisper → LLM)\n\n"
        "Память, задачи, напоминания и тулы подключим следующими шагами.",
    )
