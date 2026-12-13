from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, tzinfo

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.task import Task
from app.repositories.note_repo import NoteRepository
from app.repositories.task_repo import TaskRepository
from app.utils.time import resolve_timezone, to_local_datetime


class TaskService:
    def __init__(
        self,
        session_maker: async_sessionmaker[AsyncSession],
        timezone_name: str = "Europe/Moscow",
    ) -> None:
        self._session_maker = session_maker
        self._tz: tzinfo = resolve_timezone(timezone_name)

    def to_local(self, dt: datetime) -> datetime:
        return to_local_datetime(dt, self._tz)

    def parse_deadline(self, raw: str | None) -> datetime | None:
        if not raw or not raw.strip():
            return None
        parsed = datetime.fromisoformat(raw.strip())
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=self._tz)
        return parsed

    async def add_task(
        self,
        user_id: int,
        title: str,
        project: str | None = None,
        deadline: str | None = None,
    ) -> Task:
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("Task title cannot be empty")
        parsed_deadline = self.parse_deadline(deadline)
        clean_project = project.strip()[:100] if project and project.strip() else None

        async with self._session_maker() as session:
            repo = TaskRepository(session)
            task = await repo.create_task(
                user_id=user_id,
                title=cleaned[:500],
                project=clean_project,
                deadline=parsed_deadline,
            )
            await session.commit()
            return task

    async def list_tasks(
        self,
        user_id: int,
        project: str | None = None,
        status: str = "pending",
        limit: int = 20,
    ) -> list[Task]:
        async with self._session_maker() as session:
            repo = TaskRepository(session)
            return await repo.list_tasks(
                user_id=user_id,
                project=project,
                status=status,
                limit=limit,
            )

    async def update_task(
        self,
        user_id: int,
        task_id: int,
        *,
        title: str | None = None,
        project: str | None = None,
        deadline: str | None = None,
    ) -> Task | None:
        clean_title: str | None = None
        if title is not None:
            stripped = title.strip()
            if not stripped:
                raise ValueError("Task title cannot be empty")
            clean_title = stripped[:500]

        update_project = project is not None
        clean_project = (
            (project.strip()[:100] or None)
            if update_project and project is not None
            else None
        )

        update_deadline = deadline is not None
        parsed_deadline = self.parse_deadline(deadline) if update_deadline else None

        if clean_title is None and not update_project and not update_deadline:
            raise ValueError(
                "At least one field (title, project, deadline) is required for update"
            )

        async with self._session_maker() as session:
            repo = TaskRepository(session)
            task = await repo.update_task(
                user_id=user_id,
                task_id=task_id,
                title=clean_title,
                project=clean_project,
                deadline=parsed_deadline,
                update_project=update_project,
                update_deadline=update_deadline,
            )
            await session.commit()
            return task

    async def complete_task(self, user_id: int, task_id: int) -> Task | None:
        async with self._session_maker() as session:
            repo = TaskRepository(session)
            task = await repo.complete_task(user_id=user_id, task_id=task_id)
            await session.commit()
            return task

    async def delete_task(self, user_id: int, task_id: int) -> bool:
        async with self._session_maker() as session:
            repo = TaskRepository(session)
            deleted = await repo.delete_task(user_id=user_id, task_id=task_id)
            await session.commit()
            return deleted

    async def count_notes_for_tasks(
        self,
        user_id: int,
        task_ids: Sequence[int],
    ) -> dict[int, int]:
        if not task_ids:
            return {}
        async with self._session_maker() as session:
            return await NoteRepository(session).count_notes_by_task_ids(
                user_id, task_ids
            )
