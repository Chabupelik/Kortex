from __future__ import annotations

from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.task import Task
from app.repositories.task_repo import TaskRepository


class TaskService:
    def __init__(
        self,
        session_maker: async_sessionmaker[AsyncSession],
        timezone_name: str = "Europe/Moscow",
    ) -> None:
        self._session_maker = session_maker
        self._tz = self._resolve_timezone(timezone_name)

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return UTC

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
