from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from datetime import datetime

from aiogram import types

from app.models.note import Note
from app.models.reminder import Reminder
from app.services.note_service import NoteQueryResult
from app.services.task_service import TaskWithNoteCount
from app.utils.telegram import markdown_to_telegram_html


def pluralize_ru(count: int, one: str, few: str, many: str) -> str:
    mod100 = count % 100
    mod10 = count % 10
    if 11 <= mod100 <= 14:
        return many
    if mod10 == 1:
        return one
    if 2 <= mod10 <= 4:
        return few
    return many


def format_notes_count(count: int) -> str:
    return f"{count} {pluralize_ru(count, 'заметка', 'заметки', 'заметок')}"


def format_note_block(
    note: Note,
    to_local: Callable[[datetime], datetime],
) -> str:
    local_dt = to_local(note.updated_at or note.created_at)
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


def format_notes_query_result(
    result: NoteQueryResult,
    to_local: Callable[[datetime], datetime],
) -> str:
    query = result.query
    notes = result.notes

    if query.kind == "task":
        filter_task_id = query.task_id
        if not notes:
            return f"Заметок по задаче <code>#{filter_task_id}</code> пока нет."
        blocks = [
            f"<b>Заметки по задаче #{filter_task_id}:</b>",
            *(format_note_block(n, to_local) for n in notes),
        ]
        return "\n\n".join(blocks)

    if query.kind == "id":
        note_id = query.note_id
        if not notes:
            return f"Заметка <code>#{note_id}</code> не найдена."
        return format_note_block(notes[0], to_local)

    arg = query.query or ""
    if not notes:
        if arg:
            return f"По запросу «{html.escape(arg)}» заметок не найдено."
        return (
            "Сохранённых заметок пока нет.\n"
            "Чтобы сохранить, просто напиши идею и добавь «запиши в заметки»."
        )

    header = (
        f"<b>Заметки по запросу «{html.escape(arg)}»:</b>"
        if arg
        else "<b>Сохранённые заметки:</b>"
    )
    blocks = [header, *(format_note_block(n, to_local) for n in notes)]
    return "\n\n".join(blocks)


def format_tasks_list(
    items: Sequence[TaskWithNoteCount],
    to_local: Callable[[datetime], datetime],
) -> str:
    if not items:
        return "Открытых задач нет."

    lines = ["<b>Актуальные задачи:</b>"]
    for item in items:
        task = item.task
        proj = f"[{html.escape(task.project)}] " if task.project else ""
        deadline = ""
        if task.deadline:
            local_deadline = to_local(task.deadline)
            deadline = f" (до {local_deadline.strftime('%d.%m %H:%M')})"
        count_tag = f" · 📝 {format_notes_count(item.notes_count)}"
        lines.append(
            f"• <code>#{task.id}</code> {proj}{html.escape(task.title)}{deadline}{count_tag}"
        )
    return "\n".join(lines)


def format_reminders_list(
    reminders: Sequence[Reminder],
    to_local: Callable[[datetime], datetime],
) -> str:
    if not reminders:
        return "Активных напоминаний нет."

    lines = ["<b>Активные напоминания:</b>"]
    for rem in reminders:
        local_when = to_local(rem.run_at)
        fmt = "%d.%m %H:%M:%S" if local_when.second else "%d.%m %H:%M"
        when = local_when.strftime(fmt)
        cron = (
            f" (cron: <code>{html.escape(rem.repeat_cron)}</code>)"
            if rem.repeat_cron
            else ""
        )
        lines.append(f"• <code>#{rem.id}</code> {when} — {html.escape(rem.text)}{cron}")
    return "\n".join(lines)


def format_forward_count_prompt(count: int) -> str:
    word = pluralize_ru(
        count,
        "пересланное сообщение",
        "пересланных сообщения",
        "пересланных сообщений",
    )
    return (
        f"📥 Собрал <b>{count}</b> {word}.\nРазобрать сразу или допишешь свой вопрос?"
    )


def format_sender_name(user: types.User) -> str:
    full = (getattr(user, "full_name", "") or "").strip()
    username = getattr(user, "username", None)
    if full and username:
        return f"{full} (@{username})"
    if full:
        return full
    if username:
        return f"@{username}"
    return f"user_{user.id}"


def format_chat_label(chat: types.Chat) -> str:
    full = (getattr(chat, "full_name", "") or "").strip()
    title = (getattr(chat, "title", "") or "").strip()
    username = (getattr(chat, "username", None) or "").strip().lstrip("@")
    name = full or title
    if name and username:
        return f"{name} (@{username})"
    if name:
        return name
    if username:
        return f"@{username}"
    chat_id = getattr(chat, "id", None)
    if isinstance(chat_id, int):
        return f"chat_{chat_id}"
    return ""
