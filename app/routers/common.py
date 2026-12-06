from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command, CommandStart
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.chat_message_repo import ChatMessageRepository
from app.services.assistant_service import AssistantService

router = Router(name="common_commands")


@router.message(CommandStart())
@flags.skip_typing
async def start_command(message: types.Message) -> None:
    """Handle /start command."""
    await message.answer(
        "<b>Kortex</b> на связи.\n"
        "Отправь текстовый запрос или голосовое сообщение — отвечу с учётом контекста диалога.\n\n"
        "Команды: /help, /clear",
    )


@router.message(Command("help"))
@flags.skip_typing
async def help_command(message: types.Message) -> None:
    """Handle /help command."""
    await message.answer(
        "<b>Что уже работает:</b>\n"
        "• Текстовые сообщения с памятью последних сообщений диалога\n"
        "• Голосовые сообщения (Whisper → LLM)\n"
        "• <code>/clear</code> — сбросить историю текущего диалога\n\n"
        "Долговременная RAG-память, задачи, напоминания и тулы подключим на следующих этапах.",
    )


@router.message(Command("clear"))
@flags.skip_typing
async def clear_command(
    message: types.Message,
    assistant_service: AssistantService,
    session: AsyncSession | None = None,
) -> None:
    """Clear recent dialog history stored in PostgreSQL."""
    if message.from_user is None or session is None:
        return

    repo = ChatMessageRepository(session)
    deleted = await assistant_service.clear_history(message.from_user.id, repo)
    await message.answer(
        f"Контекст диалога очищен (удалено сообщений: <b>{deleted}</b>)."
    )
