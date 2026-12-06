from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.embeddings.local import EmbeddingProviderProtocol
from app.models.memory import Memory
from app.repositories.memory_repo import MemoryRepository

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MemoryHit:
    id: int
    content: str
    category: str
    tags: list[str]
    score: float
    created_at: str


class MemoryService:
    def __init__(
        self,
        session_maker: async_sessionmaker[AsyncSession],
        embedder: EmbeddingProviderProtocol,
    ) -> None:
        self._session_maker = session_maker
        self._embedder = embedder

    async def save_memory(
        self,
        user_id: int,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
    ) -> Memory:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty")

        clean_category = (category or "general").strip()[:64] or "general"
        clean_tags = [t.strip()[:64] for t in (tags or []) if t.strip()]
        vector = await self._embedder.embed_passage(cleaned)

        async with self._session_maker() as session:
            repo = MemoryRepository(session)
            entry = await repo.add_memory(
                user_id=user_id,
                content=cleaned,
                category=clean_category,
                tags=clean_tags,
                embedding=vector,
            )
            await session.commit()
            return entry

    async def search_memories(
        self,
        user_id: int,
        query: str,
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[MemoryHit]:
        cleaned = query.strip()
        if not cleaned:
            return []

        async with self._session_maker() as session:
            if not await MemoryRepository(session).has_memories(user_id):
                return []

        vector = await self._embedder.embed_query(cleaned)
        async with self._session_maker() as session:
            repo = MemoryRepository(session)
            matches = await repo.search_hybrid(
                user_id=user_id,
                query_text=cleaned,
                query_embedding=vector,
                limit=max(1, min(limit, 20)),
            )

        hits: list[MemoryHit] = []
        for match in matches:
            if match.score < min_score:
                continue
            mem = match.memory
            created = (
                mem.created_at.strftime("%Y-%m-%d")
                if mem.created_at is not None
                else ""
            )
            hits.append(
                MemoryHit(
                    id=mem.id,
                    content=mem.content,
                    category=mem.category,
                    tags=list(mem.tags or []),
                    score=round(match.score, 3),
                    created_at=created,
                )
            )
        return hits

    async def format_context_memories(
        self,
        user_id: int,
        query: str,
        limit: int = 5,
        min_score: float = 0.81,
        max_chars: int = 1000,
    ) -> str:
        if len(query.strip()) < 4:
            return ""
        try:
            hits = await self.search_memories(
                user_id=user_id,
                query=query,
                limit=limit,
                min_score=min_score,
            )
        except Exception:
            logger.exception("Failed to fetch RAG context for user_id=%s", user_id)
            return ""

        if not hits:
            return ""

        lines: list[str] = []
        total = 0
        for hit in hits:
            meta = ", ".join(
                p for p in (f"#{hit.id}", hit.category, hit.created_at) if p
            )
            line = f"- [{meta}] {hit.content}" if meta else f"- {hit.content}"
            if total + len(line) > max_chars:
                break
            lines.append(line)
            total += len(line)
        return "\n".join(lines)

    async def update_memory(
        self,
        user_id: int,
        memory_id: int,
        content: str,
        category: str | None = None,
        tags: list[str] | None = None,
    ) -> Memory | None:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty")

        clean_category = (
            (category.strip()[:64] or "general") if category is not None else None
        )
        clean_tags = (
            [t.strip()[:64] for t in tags if t.strip()] if tags is not None else None
        )
        vector = await self._embedder.embed_passage(cleaned)

        async with self._session_maker() as session:
            repo = MemoryRepository(session)
            entry = await repo.update_memory(
                user_id=user_id,
                memory_id=memory_id,
                content=cleaned,
                embedding=vector,
                category=clean_category,
                tags=clean_tags,
            )
            await session.commit()
            return entry

    async def delete_memory(self, user_id: int, memory_id: int) -> bool:
        async with self._session_maker() as session:
            repo = MemoryRepository(session)
            deleted = await repo.delete_memory(user_id=user_id, memory_id=memory_id)
            await session.commit()
            return deleted
