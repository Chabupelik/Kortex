from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import delete, or_, select

from app.models.note import Note
from app.repositories.base import BaseRepository


class NoteRepository(BaseRepository[Note]):
    model = Note

    async def create_note(
        self,
        user_id: int,
        title: str,
        content: str,
        category: str | None = None,
    ) -> Note:
        note = Note(
            user_id=user_id,
            title=title,
            content=content,
            category=category,
        )
        self.add(note)
        await self.flush()
        return note

    async def list_notes(
        self,
        user_id: int,
        category: str | None = None,
        query: str | None = None,
        limit: int = 20,
    ) -> list[Note]:
        stmt = select(Note).where(Note.user_id == user_id)
        if category and category.strip():
            stmt = stmt.where(Note.category.ilike(category.strip()))
        if query and query.strip():
            pattern = f"%{query.strip()}%"
            stmt = stmt.where(
                or_(Note.title.ilike(pattern), Note.content.ilike(pattern))
            )
        stmt = stmt.order_by(Note.id.desc()).limit(limit)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_note(self, user_id: int, note_id: int) -> Note | None:
        stmt = select(Note).where(Note.id == note_id, Note.user_id == user_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_note(
        self,
        user_id: int,
        note_id: int,
        *,
        title: str | None = None,
        content: str | None = None,
        category: str | None = None,
    ) -> Note | None:
        note = await self.get_note(user_id, note_id)
        if note is None:
            return None
        if title is not None:
            note.title = title
        if content is not None:
            note.content = content
        if category is not None:
            note.category = category or None
        note.updated_at = datetime.now(UTC)
        await self.flush()
        return note

    async def delete_note(self, user_id: int, note_id: int) -> bool:
        stmt = delete(Note).where(Note.id == note_id, Note.user_id == user_id)
        result = await self.session.execute(stmt)
        return bool(getattr(result, "rowcount", 0))
