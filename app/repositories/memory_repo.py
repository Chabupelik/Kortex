from __future__ import annotations

import math
import re
from dataclasses import dataclass

from sqlalchemy import case, delete, func, select

from app.models.memory import Memory
from app.repositories.base import BaseRepository


@dataclass(slots=True)
class MemoryMatch:
    memory: Memory
    score: float


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _build_or_tsquery(query_text: str) -> str:
    tokens = re.findall(r"[0-9a-zа-яё]+", query_text.lower())
    unique_terms = list(dict.fromkeys(t for t in tokens if len(t) >= 2))[:12]
    return " | ".join(unique_terms)


class MemoryRepository(BaseRepository[Memory]):
    model = Memory

    async def add_memory(
        self,
        user_id: int,
        content: str,
        category: str,
        tags: list[str],
        embedding: list[float],
    ) -> Memory:
        entry = Memory(
            user_id=user_id,
            content=content,
            category=category,
            tags=tags,
            embedding=embedding,
        )
        self.add(entry)
        await self.flush()
        return entry

    async def has_memories(self, user_id: int) -> bool:
        stmt = select(Memory.id).where(Memory.user_id == user_id).limit(1)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def list_recent(self, user_id: int, limit: int = 10) -> list[Memory]:
        if limit <= 0:
            return []
        stmt = (
            select(Memory)
            .where(Memory.user_id == user_id)
            .order_by(Memory.id.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update_memory(
        self,
        user_id: int,
        memory_id: int,
        content: str,
        embedding: list[float],
        category: str | None = None,
        tags: list[str] | None = None,
    ) -> Memory | None:
        stmt = select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        entry = result.scalar_one_or_none()
        if entry is None:
            return None

        entry.content = content
        entry.embedding = embedding
        if category is not None:
            entry.category = category
        if tags is not None:
            entry.tags = tags
        await self.flush()
        return entry

    async def delete_memory(self, user_id: int, memory_id: int) -> bool:
        stmt = delete(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        return bool(getattr(result, "rowcount", 0))

    async def search_hybrid(
        self,
        user_id: int,
        query_text: str,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[MemoryMatch]:
        if limit <= 0:
            return []

        bind = self.session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            return await self._search_postgres(
                user_id=user_id,
                query_text=query_text,
                query_embedding=query_embedding,
                limit=limit,
            )
        return await self._search_fallback(
            user_id=user_id,
            query_text=query_text,
            query_embedding=query_embedding,
            limit=limit,
        )

    async def _search_postgres(
        self,
        user_id: int,
        query_text: str,
        query_embedding: list[float],
        limit: int,
    ) -> list[MemoryMatch]:
        vec_score = 1.0 - Memory.embedding.cosine_distance(query_embedding)
        exact_boost = case(
            (Memory.content.ilike(f"%{query_text.strip()}%"), 0.2),
            else_=0.0,
        )
        or_expr = _build_or_tsquery(query_text)
        if or_expr:
            fts_score = func.coalesce(
                func.ts_rank(
                    func.to_tsvector("russian", Memory.content),
                    func.to_tsquery("russian", or_expr),
                ),
                0.0,
            )
            hybrid_expr = (
                vec_score + 0.25 * func.least(10.0 * fts_score, 1.0) + exact_boost
            )
        else:
            hybrid_expr = vec_score + exact_boost

        hybrid_score = hybrid_expr.label("score")

        stmt = (
            select(Memory, hybrid_score)
            .where(Memory.user_id == user_id)
            .order_by(hybrid_score.desc(), Memory.id.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [MemoryMatch(memory=row[0], score=float(row[1])) for row in result.all()]

    async def _search_fallback(
        self,
        user_id: int,
        query_text: str,
        query_embedding: list[float],
        limit: int,
    ) -> list[MemoryMatch]:
        stmt = select(Memory).where(Memory.user_id == user_id)
        result = await self.session.execute(stmt)
        memories = list(result.scalars().all())

        tokens = [
            re.sub(r"[^\w]", "", t.lower()) for t in query_text.split() if len(t) >= 3
        ]
        tokens = [t for t in tokens if t]
        matches: list[MemoryMatch] = []
        for entry in memories:
            vec_sim = _cosine_similarity(list(entry.embedding), query_embedding)
            lowered = entry.content.lower()
            lexical_hits = (
                sum(1 for t in tokens if t in lowered) / len(tokens) if tokens else 0.0
            )
            exact = 0.2 if query_text.strip().lower() in lowered else 0.0
            score = vec_sim + 0.25 * lexical_hits + exact
            matches.append(MemoryMatch(memory=entry, score=score))

        matches.sort(key=lambda m: (m.score, m.memory.id), reverse=True)
        return matches[:limit]
