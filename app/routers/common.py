from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command, CommandStart
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.chat_message_repo import ChatMessageRepository
from app.services.assistant_service import AssistantService
from app.services.forward_buffer_service import ForwardBufferService

router = Router(name="common_commands")


@router.message(CommandStart())
@flags.skip_typing
async def start_command(message: types.Message) -> None:
    """Handle /start command."""
    await message.answer(
        "<b>Kortex</b> на связи.\n"
        "Отправь текстовый запрос, голосовое или перешли пачку сообщений — "
        "отвечу с учётом контекста диалога.\n\n"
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
        "• Пакетный приём пересланных сообщений (можно нажать кнопку или дописать свой вопрос)\n"
        "• <code>/clear</code> — сбросить историю текущего диалога\n\n"
        "Долговременная RAG-память, задачи, напоминания и тулы подключим на следующих этапах.",
    )


@router.message(Command("clear"))
@flags.skip_typing
async def clear_command(
    message: types.Message,
    assistant_service: AssistantService,
    session: AsyncSession | None = None,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    """Clear recent dialog history and any pending forwarded messages."""
    if message.from_user is None:
        return

    if forward_buffer is not None:
        forward_buffer.clear(message.from_user.id)

    if session is None:
        return

    repo = ChatMessageRepository(session)
    deleted = await assistant_service.clear_history(message.from_user.id, repo)
    await message.answer(
        f"Контекст диалога очищен (удалено сообщений: <b>{deleted}</b>)."
    )
