from __future__ import annotations

from aiogram import types
from aiogram.filters import BaseFilter

from app.services.note_service import NoteQuery, parse_note_command_text


class NoteQueryFilter(BaseFilter):
    async def __call__(self, message: types.Message) -> dict[str, NoteQuery]:
        return {"note_query": parse_note_command_text(message.text or "")}
