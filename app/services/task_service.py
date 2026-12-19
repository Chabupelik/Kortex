from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.task import Task
from app.repositories.note_repo import NoteRepository
from app.repositories.task_repo import TaskRepository
from app.utils.time import resolve_timezone, to_local_datetime


@dataclass(slots=True)
class TaskWithNoteCount:
    task: Task
    notes_count: int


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

        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            return await repo.create_task(
                user_id=user_id,
                title=cleaned[:500],
                project=clean_project,
                deadline=parsed_deadline,
            )

    async def add_tasks(
        self,
        user_id: int,
        titles: Sequence[str],
        project: str | None = None,
        deadline: str | None = None,
    ) -> list[Task]:
        clean_titles = [t.strip()[:500] for t in titles if t and t.strip()]
        if not clean_titles:
            raise ValueError("Task titles cannot be empty")
        parsed_deadline = self.parse_deadline(deadline)
        clean_project = project.strip()[:100] if project and project.strip() else None

        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            created: list[Task] = []
            for title in clean_titles:
                created.append(
                    await repo.create_task(
                        user_id=user_id,
                        title=title,
                        project=clean_project,
                        deadline=parsed_deadline,
                    )
                )
            return created

    async def list_tasks(
        self,
        user_id: int,
        project: str | None = None,
        status: str = "pending",
        limit: int = 50,
    ) -> list[Task]:
        async with self._session_maker() as session:
            repo = TaskRepository(session)
            return await repo.list_tasks(
                user_id=user_id,
                project=project,
                status=status,
                limit=limit,
            )

    async def list_tasks_with_note_counts(
        self,
        user_id: int,
        project: str | None = None,
        status: str = "pending",
        limit: int = 50,
    ) -> list[TaskWithNoteCount]:
        async with self._session_maker() as session:
            tasks = await TaskRepository(session).list_tasks(
                user_id=user_id,
                project=project,
                status=status,
                limit=limit,
            )
            if not tasks:
                return []
            counts = await NoteRepository(session).count_notes_by_task_ids(
                user_id, [task.id for task in tasks]
            )
            return [
                TaskWithNoteCount(task=task, notes_count=counts.get(task.id, 0))
                for task in tasks
            ]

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

        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            return await repo.update_task(
                user_id=user_id,
                task_id=task_id,
                title=clean_title,
                project=clean_project,
                deadline=parsed_deadline,
                update_project=update_project,
                update_deadline=update_deadline,
            )

    async def complete_task(self, user_id: int, task_id: int) -> Task | None:
        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            return await repo.complete_task(user_id=user_id, task_id=task_id)

    async def complete_tasks(
        self,
        user_id: int,
        task_ids: Sequence[int],
    ) -> tuple[list[int], list[int]]:
        unique_ids = list(dict.fromkeys(task_ids))
        completed_ids: list[int] = []
        not_found_ids: list[int] = []
        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            for tid in unique_ids:
                task = await repo.complete_task(user_id=user_id, task_id=tid)
                if task is None:
                    not_found_ids.append(tid)
                else:
                    completed_ids.append(task.id)
        return completed_ids, not_found_ids

    async def delete_task(self, user_id: int, task_id: int) -> bool:
        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            return await repo.delete_task(user_id=user_id, task_id=task_id)

    async def delete_tasks(
        self,
        user_id: int,
        task_ids: Sequence[int],
    ) -> tuple[list[int], list[int]]:
        unique_ids = list(dict.fromkeys(task_ids))
        deleted_ids: list[int] = []
        not_found_ids: list[int] = []
        async with self._session_maker.begin() as session:
            repo = TaskRepository(session)
            for tid in unique_ids:
                if await repo.delete_task(user_id=user_id, task_id=tid):
                    deleted_ids.append(tid)
                else:
                    not_found_ids.append(tid)
        return deleted_ids, not_found_ids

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
