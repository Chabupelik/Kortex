from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.note import Note
from app.repositories.note_repo import NoteRepository
from app.repositories.task_repo import TaskRepository
from app.utils.time import resolve_timezone, to_local_datetime

_TASK_QUERY_RE = re.compile(r"(?:task|задача|таска|t)\s*#?(\d+)", re.IGNORECASE)
_ID_QUERY_RE = re.compile(r"#?(\d+)")


@dataclass(slots=True)
class NoteQuery:
    kind: Literal["task", "id", "search", "all"]
    task_id: int | None = None
    note_id: int | None = None
    query: str | None = None


@dataclass(slots=True)
class NoteQueryResult:
    query: NoteQuery
    notes: list[Note]


def parse_note_query(raw_arg: str) -> NoteQuery:
    arg = raw_arg.strip()
    if not arg:
        return NoteQuery(kind="all")

    task_match = _TASK_QUERY_RE.fullmatch(arg)
    if task_match is not None:
        return NoteQuery(kind="task", task_id=int(task_match.group(1)))

    id_match = _ID_QUERY_RE.fullmatch(arg)
    if id_match is not None:
        return NoteQuery(kind="id", note_id=int(id_match.group(1)))

    return NoteQuery(kind="search", query=arg)


def parse_note_command_text(raw_text: str) -> NoteQuery:
    parts = raw_text.strip().split(maxsplit=1)
    arg = parts[1] if len(parts) > 1 else ""
    return parse_note_query(arg)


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
        task_id: int | None = None,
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

        async with self._session_maker.begin() as session:
            if task_id is not None:
                linked_task = await TaskRepository(session).get_task(user_id, task_id)
                if linked_task is None:
                    raise ValueError(f"Задача #{task_id} не найдена")
            repo = NoteRepository(session)
            return await repo.create_note(
                user_id=user_id,
                title=clean_title,
                content=clean_content,
                category=clean_category,
                task_id=task_id,
            )

    async def list_notes(
        self,
        user_id: int,
        category: str | None = None,
        query: str | None = None,
        task_id: int | None = None,
        unlinked_only: bool = False,
        limit: int = 20,
    ) -> list[Note]:
        async with self._session_maker() as session:
            repo = NoteRepository(session)
            return await repo.list_notes(
                user_id=user_id,
                category=category,
                query=query,
                task_id=task_id,
                unlinked_only=unlinked_only,
                limit=limit,
            )

    async def get_note(self, user_id: int, note_id: int) -> Note | None:
        async with self._session_maker() as session:
            repo = NoteRepository(session)
            return await repo.get_note(user_id=user_id, note_id=note_id)

    async def resolve_query(
        self,
        user_id: int,
        query: NoteQuery,
        *,
        limit: int = 20,
    ) -> NoteQueryResult:
        if query.kind == "task":
            notes = await self.list_notes(
                user_id,
                task_id=query.task_id,
                limit=limit,
            )
            return NoteQueryResult(query=query, notes=notes)

        if query.kind == "id":
            note = (
                await self.get_note(user_id, query.note_id)
                if query.note_id is not None
                else None
            )
            return NoteQueryResult(
                query=query, notes=[note] if note is not None else []
            )

        notes = await self.list_notes(
            user_id,
            query=query.query,
            limit=limit,
        )
        return NoteQueryResult(query=query, notes=notes)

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
        clean_title = (
            title.strip()[:200] if title is not None and title.strip() else None
        )
        clean_content = (
            content.strip()[:4000] if content is not None and content.strip() else None
        )
        clean_category = category.strip()[:64] if category is not None else None

        async with self._session_maker.begin() as session:
            if update_task_id and task_id is not None:
                linked_task = await TaskRepository(session).get_task(user_id, task_id)
                if linked_task is None:
                    raise ValueError(f"Задача #{task_id} не найдена")
            repo = NoteRepository(session)
            return await repo.update_note(
                user_id=user_id,
                note_id=note_id,
                title=clean_title,
                content=clean_content,
                category=clean_category,
                task_id=task_id,
                update_task_id=update_task_id,
            )

    async def count_notes_by_task_ids(
        self,
        user_id: int,
        task_ids: Sequence[int],
    ) -> dict[int, int]:
        if not task_ids:
            return {}
        async with self._session_maker() as session:
            repo = NoteRepository(session)
            return await repo.count_notes_by_task_ids(user_id, task_ids)

    async def delete_note(self, user_id: int, note_id: int) -> bool:
        async with self._session_maker.begin() as session:
            repo = NoteRepository(session)
            return await repo.delete_note(user_id=user_id, note_id=note_id)
