from __future__ import annotations

import contextlib
import html
import logging

from aiogram import Router, flags, types
from aiogram.filters import Command, CommandStart

from app.services.assistant_service import AssistantService
from app.services.briefing_service import BriefingService
from app.services.forward_buffer_service import ForwardBufferService
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService
from app.utils.telegram import (
    answer_html_long,
    answer_media_album,
    answer_photo_file,
)

logger = logging.getLogger(__name__)

router = Router(name="common_commands")


@router.message(CommandStart())
@flags.skip_typing
async def start_command(message: types.Message) -> None:
    await message.answer(
        "<b>Kortex</b> на связи.\n"
        "Пиши текстом, кидай голосовые или пересылай пачки сообщений — "
        "помню диалог, веду заметки, задачи и напоминания.\n\n"
        "Команды: /briefing, /tasks, /reminders, /clear, /help",
    )


@router.message(Command("help"))
@flags.skip_typing
async def help_command(message: types.Message) -> None:
    await message.answer(
        "<b>Что умею:</b>\n"
        "• Текстовый и голосовой диалог (Whisper → LLM) с памятью диалога\n"
        "• Личная RAG-память о тебе, проектах и заметках (<code>pgvector</code> + FastEmbed)\n"
        "• Утренний брифинг: погода, планы и свежие новости (<code>/briefing</code>)\n"
        "• Проектные задачи (<code>/tasks</code>) и напоминания (<code>/reminders</code>)\n"
        "• Живой поиск в интернете, чтение ссылок и погода\n"
        "• Точные расчёты через изолированный Python\n"
        "• Чтение скриншотов/фото и документов (PDF, DOCX, PPTX, XLSX, код, логи)\n"
        "• Пакетный приём пересланных сообщений и <code>/clear</code> для сброса диалога",
    )


@router.message(Command("tasks"))
@flags.skip_typing
async def tasks_command(
    message: types.Message,
    task_service: TaskService,
) -> None:
    if message.from_user is None:
        return

    tasks = await task_service.list_tasks(message.from_user.id, status="pending")
    if not tasks:
        await message.answer("Открытых задач нет.")
        return

    lines = ["<b>Актуальные задачи:</b>"]
    for task in tasks:
        proj = f"[{html.escape(task.project)}] " if task.project else ""
        deadline = ""
        if task.deadline:
            local_deadline = task_service.to_local(task.deadline)
            deadline = f" (до {local_deadline.strftime('%d.%m %H:%M')})"
        lines.append(
            f"• <code>#{task.id}</code> {proj}{html.escape(task.title)}{deadline}"
        )
    await message.answer("\n".join(lines))


@router.message(Command("reminders"))
@flags.skip_typing
async def reminders_command(
    message: types.Message,
    reminder_service: ReminderService,
) -> None:
    if message.from_user is None:
        return

    reminders = await reminder_service.list_reminders(message.from_user.id)
    if not reminders:
        await message.answer("Активных напоминаний нет.")
        return

    lines = ["<b>Активные напоминания:</b>"]
    for rem in reminders:
        local_when = reminder_service.to_local(rem.run_at)
        fmt = "%d.%m %H:%M:%S" if local_when.second else "%d.%m %H:%M"
        when = local_when.strftime(fmt)
        cron = (
            f" (cron: <code>{html.escape(rem.repeat_cron)}</code>)"
            if rem.repeat_cron
            else ""
        )
        lines.append(f"• <code>#{rem.id}</code> {when} — {html.escape(rem.text)}{cron}")
    await message.answer("\n".join(lines))


@router.message(Command("briefing", "digest"))
async def briefing_command(
    message: types.Message,
    briefing_service: BriefingService | None = None,
) -> None:
    if message.from_user is None:
        return
    if briefing_service is None:
        await message.answer("Сервис брифинга не настроен.")
        return

    status_msg = await message.answer(
        "⏳ Собираю утренний выпуск: погода, планы, новости и фото..."
    )
    try:
        pkg = await briefing_service.build_briefing_package_for_user(
            message.from_user.id
        )
    except Exception:
        logger.exception("Failed to build manual briefing")
        with contextlib.suppress(Exception):
            await status_msg.delete()
        await message.answer("Не удалось собрать брифинг. Попробуй чуть позже.")
        return

    with contextlib.suppress(Exception):
        await status_msg.delete()

    if pkg.overview_page is not None or pkg.pages:
        if pkg.overview_page is not None:
            try:
                await answer_photo_file(message, *pkg.overview_page)
            except Exception:
                logger.warning(
                    "Failed to send briefing overview photo, falling back to HTML text",
                    exc_info=True,
                )
                await answer_html_long(message, pkg.summary_html)
        else:
            await answer_html_long(message, pkg.summary_html)

        if pkg.pages:
            try:
                await answer_media_album(message, pkg.pages)
                return
            except Exception:
                logger.warning(
                    "Failed to send briefing album, falling back to HTML text",
                    exc_info=True,
                )
        if pkg.news_html:
            await answer_html_long(message, pkg.news_html)
        return

    await answer_html_long(message, pkg.html_fallback)


@router.message(Command("clear"))
@flags.skip_typing
async def clear_command(
    message: types.Message,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    if message.from_user is None:
        return

    if forward_buffer is not None:
        forward_buffer.clear(message.from_user.id)

    deleted = await assistant_service.clear_history(message.from_user.id)
    await message.answer(
        f"Контекст диалога очищен (удалено сообщений: <b>{deleted}</b>)."
    )
