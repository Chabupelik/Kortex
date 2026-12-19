from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import httpx
import trafilatura

from app.core.config import normalize_user_language
from app.integrations.web.common import (
    _CYRILLIC_RE,
    _MAX_FETCH_BYTES,
    _MAX_FETCH_CHARS,
    _validate_public_url,
)
from app.integrations.web.news import (
    download_images,
    enrich_news_items,
    fetch_news_digest,
    fetch_rss_feed,
    search_google_news_rss,
)
from app.integrations.web.search import (
    search_ddgs,
    search_ddgs_news,
    search_tavily,
)
from app.integrations.web.youtube import (
    extract_youtube_video_id,
    fetch_youtube_video,
)


class WebIntegration:
    def __init__(
        self,
        tavily_api_key: str = "",
        city_rss_urls: Sequence[str] | None = None,
        user_language: str = "ru",
    ) -> None:
        self._tavily_api_key = tavily_api_key.strip()
        self._city_rss_urls = [url.strip() for url in (city_rss_urls or ()) if url.strip()]
        self._user_language = normalize_user_language(user_language)

    @property
    def user_language(self) -> str:
        return self._user_language

    async def search(
        self,
        query: str,
        max_results: int = 5,
        *,
        freshness: str | None = None,
    ) -> dict[str, Any]:
        cleaned = query.strip()
        if not cleaned:
            return {"status": "error", "error": "Empty search query"}

        limit = max(1, min(max_results, 10))
        if self._tavily_api_key:
            tavily_res = await self._search_tavily(
                cleaned,
                limit,
                topic="general",
                freshness=freshness,
            )
            if tavily_res is not None and tavily_res.get("results"):
                return tavily_res

        return await self._search_ddgs(
            cleaned,
            limit,
            freshness=freshness,
        )

    async def search_news(
        self,
        query: str,
        max_results: int = 5,
        *,
        days: int = 2,
        language: str | None = None,
    ) -> dict[str, Any]:
        cleaned = query.strip()
        if not cleaned:
            return {"status": "error", "error": "Empty news query"}

        limit = max(1, min(max_results, 12))
        clamped_days = max(1, min(days, 30))
        freshness = "day" if clamped_days <= 2 else ("week" if clamped_days <= 7 else "month")

        if self._tavily_api_key:
            tavily_res = await self._search_tavily(
                cleaned,
                limit,
                topic="news",
                freshness=freshness,
            )
            if tavily_res is not None and tavily_res.get("results"):
                return tavily_res

        use_ru = (
            language == "ru"
            if language in {"ru", "en"}
            else (bool(_CYRILLIC_RE.search(cleaned)) or self._user_language == "ru")
        )
        rss_items = await self._search_google_news_rss(
            cleaned,
            limit,
            days=clamped_days,
            is_ru=use_ru,
        )
        if not rss_items and clamped_days < 7:
            rss_items = await self._search_google_news_rss(
                cleaned,
                limit,
                days=7,
                is_ru=use_ru,
            )
        if rss_items:
            return {
                "source": "google_news_rss",
                "topic": "news",
                "results": rss_items,
            }

        news_items = await self._search_ddgs_news(
            cleaned,
            limit,
            freshness=freshness,
            region="ru-ru" if use_ru else None,
        )
        if news_items:
            return {
                "source": "duckduckgo_news",
                "topic": "news",
                "results": news_items,
            }

        return await self._search_ddgs(cleaned, limit, freshness=freshness)

    async def _search_tavily(
        self,
        query: str,
        max_results: int,
        *,
        topic: str = "general",
        freshness: str | None = None,
    ) -> dict[str, Any] | None:
        return await search_tavily(
            self._tavily_api_key,
            query,
            max_results,
            topic=topic,
            freshness=freshness,
        )

    async def _search_google_news_rss(
        self,
        query: str,
        max_results: int,
        *,
        days: int = 2,
        is_ru: bool | None = None,
    ) -> list[dict[str, Any]]:
        return await search_google_news_rss(
            query,
            max_results,
            days=days,
            is_ru=is_ru,
        )

    async def _search_ddgs_news(
        self,
        query: str,
        max_results: int,
        *,
        freshness: str | None = None,
        region: str | None = None,
    ) -> list[dict[str, Any]]:
        return await search_ddgs_news(
            query,
            max_results,
            freshness=freshness,
            region=region,
        )

    async def _search_ddgs(
        self,
        query: str,
        max_results: int,
        *,
        freshness: str | None = None,
    ) -> dict[str, Any]:
        return await search_ddgs(
            query,
            max_results,
            freshness=freshness,
        )

    async def fetch_rss_feed(
        self,
        url: str,
        *,
        source_name: str = "",
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        return await fetch_rss_feed(url, source_name=source_name, limit=limit)

    async def enrich_news_items(
        self,
        items: list[dict[str, Any]],
        *,
        max_items: int = 5,
        max_chars: int = 600,
    ) -> list[dict[str, Any]]:
        return await enrich_news_items(items, max_items=max_items, max_chars=max_chars)

    async def download_images(
        self,
        urls: Sequence[str],
        *,
        max_bytes: int = 3 * 1024 * 1024,
    ) -> dict[str, bytes]:
        return await download_images(urls, max_bytes=max_bytes)

    async def fetch_news_digest(
        self,
        city: str,
        *,
        max_age_hours: int = 36,
        per_section: int = 16,
        enrich: bool = False,
        max_enrich_per_section: int = 8,
    ) -> dict[str, list[dict[str, Any]]]:
        return await fetch_news_digest(
            city,
            city_rss_urls=self._city_rss_urls,
            user_language=self._user_language,
            max_age_hours=max_age_hours,
            per_section=per_section,
            enrich=enrich,
            max_enrich_per_section=max_enrich_per_section,
            rss_fetcher=self.fetch_rss_feed,
            news_searcher=self.search_news,
            enricher=self.enrich_news_items,
        )

    async def _fetch_youtube_video(self, video_id: str) -> dict[str, Any]:
        return await fetch_youtube_video(video_id, user_language=self._user_language)

    async def fetch_url(self, url: str) -> dict[str, Any]:
        cleaned = url.strip().strip("<>\"'»«")
        if (
            "://" not in cleaned
            and not cleaned.startswith("/")
            and ":" not in cleaned.split("/", 1)[0]
            and "." in cleaned.split("/", 1)[0]
        ):
            cleaned = f"https://{cleaned}"
        safe_url = await asyncio.to_thread(_validate_public_url, cleaned)

        yt_id = extract_youtube_video_id(safe_url)
        if yt_id is not None:
            return await self._fetch_youtube_video(yt_id)

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "KortexBot/1.0"},
        ) as client:
            resp = await client.get(safe_url)
            resp.raise_for_status()

        raw_bytes = resp.content[:_MAX_FETCH_BYTES]
        text_body = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
        content_type = resp.headers.get("content-type", "").lower()

        if "text/plain" in content_type or "application/json" in content_type:
            extracted = text_body.strip()
        else:
            extracted = await asyncio.to_thread(
                lambda: (
                    trafilatura.extract(
                        text_body,
                        include_links=False,
                        include_tables=True,
                    )
                    or ""
                )
            )
            if not extracted:
                extracted = text_body.strip()

        if len(extracted) > _MAX_FETCH_CHARS:
            extracted = f"{extracted[:_MAX_FETCH_CHARS].rstrip()}…[truncated]"

        return {
            "url": str(resp.url),
            "content": extracted,
        }
