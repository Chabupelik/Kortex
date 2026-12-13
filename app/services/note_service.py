from __future__ import annotations

from datetime import datetime, tzinfo

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.note import Note
from app.repositories.note_repo import NoteRepository
from app.utils.time import resolve_timezone, to_local_datetime


class NoteService:
    def __init__(
        self,
        session_maker: async_sessionmaker[AsyncSession],
        timezone_name: str = "Europe/Moscow",
    ) -> None:
        self._session_maker = session_maker
        self._tz: tzinfo = resolve_timezone(timezone_name)

    def to_local(self, dt: datetime) -> datetime:
        return to_local_datetime(dt, self._tz)

    async def add_note(
        self,
        user_id: int,
        title: str,
        content: str,
        category: str | None = None,
    ) -> Note:
        clean_title = title.strip()[:200]
        clean_content = content.strip()[:4000]
        if not clean_title:
            raise ValueError("Note title cannot be empty")
        if not clean_content:
            raise ValueError("Note content cannot be empty")
        clean_category = (
            category.strip()[:64] if category and category.strip() else None
        )

        async with self._session_maker() as session:
            repo = NoteRepository(session)
            note = await repo.create_note(
                user_id=user_id,
                title=clean_title,
                content=clean_content,
                category=clean_category,
            )
            await session.commit()
            return note

    async def list_notes(
        self,
        user_id: int,
        category: str | None = None,
        query: str | None = None,
        limit: int = 20,
    ) -> list[Note]:
        async with self._session_maker() as session:
            repo = NoteRepository(session)
            return await repo.list_notes(
                user_id=user_id,
                category=category,
                query=query,
                limit=limit,
            )

    async def get_note(self, user_id: int, note_id: int) -> Note | None:
        async with self._session_maker() as session:
            repo = NoteRepository(session)
            return await repo.get_note(user_id=user_id, note_id=note_id)

    async def update_note(
        self,
        user_id: int,
        note_id: int,
        *,
        title: str | None = None,
        content: str | None = None,
        category: str | None = None,
    ) -> Note | None:
        clean_title = (
            title.strip()[:200] if title is not None and title.strip() else None
        )
        clean_content = (
            content.strip()[:4000] if content is not None and content.strip() else None
        )
        clean_category = category.strip()[:64] if category is not None else None

        async with self._session_maker() as session:
            repo = NoteRepository(session)
            note = await repo.update_note(
                user_id=user_id,
                note_id=note_id,
                title=clean_title,
                content=clean_content,
                category=clean_category,
            )
            await session.commit()
            return note

    async def delete_note(self, user_id: int, note_id: int) -> bool:
        async with self._session_maker() as session:
            repo = NoteRepository(session)
            deleted = await repo.delete_note(user_id=user_id, note_id=note_id)
            await session.commit()
            return deleted
