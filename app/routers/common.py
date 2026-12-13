from __future__ import annotations

import contextlib
import html
import logging
import re

from aiogram import Router, flags, types
from aiogram.filters import Command, CommandStart

from app.models.note import Note
from app.services.assistant_service import AssistantService
from app.services.briefing_service import BriefingService
from app.services.forward_buffer_service import ForwardBufferService
from app.services.note_service import NoteService
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService
from app.utils.telegram import (
    answer_html_long,
    answer_media_album,
    answer_photo_file,
    markdown_to_telegram_html,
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


def _format_notes_count(count: int) -> str:
    mod100 = count % 100
    mod10 = count % 10
    if 11 <= mod100 <= 14:
        word = "заметок"
    elif mod10 == 1:
        word = "заметка"
    elif 2 <= mod10 <= 4:
        word = "заметки"
    else:
        word = "заметок"
    return f"{count} {word}"


def _format_note_block(note: Note, note_service: NoteService) -> str:
    local_dt = note_service.to_local(note.updated_at or note.created_at)
    meta_parts: list[str] = []
    if note.task_id is not None:
        meta_parts.append(f"задача #{note.task_id}")
    if note.category:
        meta_parts.append(html.escape(note.category))
    meta_parts.append(local_dt.strftime("%d.%m"))
    meta_tag = f" <i>[{' · '.join(meta_parts)}]</i>"
    return (
        f"📝 <b>{html.escape(note.title)}</b> (<code>#{note.id}</code>){meta_tag}\n"
        f"{markdown_to_telegram_html(note.content)}"
    )


@router.message(Command("notes"))
@flags.skip_typing
async def notes_command(
    message: types.Message,
    note_service: NoteService | None = None,
) -> None:
    if message.from_user is None:
        return
    if note_service is None:
        await message.answer("Сервис заметок не настроен.")
        return

    raw_text = (message.text or "").strip()
    parts = raw_text.split(maxsplit=1)
    arg = parts[1].strip() if len(parts) > 1 else ""

    task_match = (
        re.fullmatch(r"(?:task|задача|таска|t)\s*#?(\d+)", arg, re.IGNORECASE)
        if arg
        else None
    )
    if task_match is not None:
        filter_task_id = int(task_match.group(1))
        notes = await note_service.list_notes(
            message.from_user.id,
            task_id=filter_task_id,
            limit=20,
        )
        if not notes:
            await message.answer(
                f"Заметок по задаче <code>#{filter_task_id}</code> пока нет."
            )
            return
        blocks = [
            f"<b>Заметки по задаче #{filter_task_id}:</b>",
            *(_format_note_block(n, note_service) for n in notes),
        ]
        await answer_html_long(message, "\n\n".join(blocks))
        return

    id_match = re.fullmatch(r"#?(\d+)", arg) if arg else None
    if id_match is not None:
        note_id = int(id_match.group(1))
        note = await note_service.get_note(message.from_user.id, note_id)
        if note is None:
            await message.answer(f"Заметка <code>#{note_id}</code> не найдена.")
            return
        await answer_html_long(message, _format_note_block(note, note_service))
        return

    notes = await note_service.list_notes(
        message.from_user.id,
        query=arg or None,
        limit=20,
    )
    if not notes:
        if arg:
            await message.answer(f"По запросу «{html.escape(arg)}» заметок не найдено.")
        else:
            await message.answer(
                "Сохранённых заметок пока нет.\n"
                "Чтобы сохранить, просто напиши идею и добавь «запиши в заметки»."
            )
        return

    header = (
        f"<b>Заметки по запросу «{html.escape(arg)}»:</b>"
        if arg
        else "<b>Сохранённые заметки:</b>"
    )
    blocks = [header, *(_format_note_block(n, note_service) for n in notes)]
    await answer_html_long(message, "\n\n".join(blocks))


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

    note_counts = await task_service.count_notes_for_tasks(
        message.from_user.id,
        [task.id for task in tasks],
    )
    lines = ["<b>Актуальные задачи:</b>"]
    for task in tasks:
        proj = f"[{html.escape(task.project)}] " if task.project else ""
        deadline = ""
        if task.deadline:
            local_deadline = task_service.to_local(task.deadline)
            deadline = f" (до {local_deadline.strftime('%d.%m %H:%M')})"
        count_tag = f" · 📝 {_format_notes_count(note_counts.get(task.id, 0))}"
        lines.append(
            f"• <code>#{task.id}</code> {proj}{html.escape(task.title)}{deadline}{count_tag}"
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
        "⏳ Собираю выпуск: погода, планы, новости и фото..."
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
