from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import delete, func, or_, select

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
        task_id: int | None = None,
    ) -> Note:
        note = Note(
            user_id=user_id,
            title=title,
            content=content,
            category=category,
            task_id=task_id,
        )
        self.add(note)
        await self.flush()
        return note

    async def list_notes(
        self,
        user_id: int,
        category: str | None = None,
        query: str | None = None,
        task_id: int | None = None,
        unlinked_only: bool = False,
        limit: int = 20,
    ) -> list[Note]:
        stmt = select(Note).where(Note.user_id == user_id)
        if task_id is not None:
            stmt = stmt.where(Note.task_id == task_id)
        elif unlinked_only:
            stmt = stmt.where(Note.task_id.is_(None))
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
        task_id: int | None = None,
        update_task_id: bool = False,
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
        if update_task_id:
            note.task_id = task_id
        note.updated_at = datetime.now(UTC)
        await self.flush()
        return note

    async def count_notes_by_task_ids(
        self,
        user_id: int,
        task_ids: Sequence[int],
    ) -> dict[int, int]:
        if not task_ids:
            return {}
        stmt = (
            select(Note.task_id, func.count(Note.id))
            .where(Note.user_id == user_id, Note.task_id.in_(list(task_ids)))
            .group_by(Note.task_id)
        )
        result = await self.session.execute(stmt)
        return {int(tid): int(cnt) for tid, cnt in result.all() if tid is not None}

    async def delete_note(self, user_id: int, note_id: int) -> bool:
        stmt = delete(Note).where(Note.id == note_id, Note.user_id == user_id)
        result = await self.session.execute(stmt)
        return bool(getattr(result, "rowcount", 0))
