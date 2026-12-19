from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command, CommandStart

from app.filters import HasUserFilter
from app.services.assistant_service import AssistantService
from app.services.forward_buffer_service import ForwardBufferService

router = Router(name="common_commands")


@router.message(CommandStart())
@flags.skip_typing
async def start_command(message: types.Message) -> None:
    await message.answer(
        "<b>Kortex</b> на связи.\n"
        "Пиши текстом, кидай голосовые или пересылай пачки сообщений — "
        "помню диалог, веду заметки, задачи и напоминания.\n\n"
        "Команды: /briefing, /notes, /tasks, /reminders, /clear, /help",
    )


@router.message(Command("help"))
@flags.skip_typing
async def help_command(message: types.Message) -> None:
    await message.answer(
        "<b>Что умею:</b>\n"
        "• Текстовый и голосовой диалог (Whisper → LLM) с памятью диалога\n"
        "• Личная RAG-память о тебе и проектах (<code>pgvector</code> + FastEmbed)\n"
        "• Структурированные заметки и идеи с заголовками (<code>/notes</code>)\n"
        "• Утренний брифинг: погода, планы и свежие новости (<code>/briefing</code>)\n"
        "• Проектные задачи (<code>/tasks</code>) и напоминания (<code>/reminders</code>)\n"
        "• Живой поиск в интернете, чтение ссылок и погода\n"
        "• Точные расчёты через изолированный Python\n"
        "• Чтение скриншотов/фото и документов (PDF, DOCX, PPTX, XLSX, код, логи)\n"
        "• Пакетный приём пересланных сообщений и <code>/clear</code> для сброса диалога",
    )


@router.message(Command("clear"), HasUserFilter())
@flags.skip_typing
async def clear_command(
    message: types.Message,
    user: types.User,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    if forward_buffer is not None:
        forward_buffer.clear(user.id)

    deleted = await assistant_service.clear_history(user.id)
    await message.answer(
        f"Контекст диалога очищен (удалено сообщений: <b>{deleted}</b>)."
    )
