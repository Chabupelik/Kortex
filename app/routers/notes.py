from __future__ import annotations

from aiogram import Router, flags, types
from aiogram.filters import Command

from app.filters import HasUserFilter, NoteQueryFilter
from app.services.note_service import NoteQuery, NoteService
from app.utils.formatters import format_notes_query_result
from app.utils.telegram import answer_html_long

router = Router(name="notes_commands")
router.message.filter(HasUserFilter())


@router.message(Command("notes"), NoteQueryFilter())
@flags.skip_typing
async def notes_command(
    message: types.Message,
    user: types.User,
    note_service: NoteService,
    note_query: NoteQuery,
) -> None:
    result = await note_service.resolve_query(user.id, note_query, limit=20)
    await answer_html_long(
        message,
        format_notes_query_result(result, note_service.to_local),
    )
