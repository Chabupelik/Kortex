from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from app.integrations.web.common import (
    _detect_region,
    _freshness_to_timelimit,
    _parse_published_at,
    _sort_and_format_results,
)

logger = logging.getLogger(__name__)

_TAVILY_ENDPOINT = "https://api.tavily.com/search"


async def search_tavily(
    api_key: str,
    query: str,
    max_results: int,
    *,
    topic: str = "general",
    freshness: str | None = None,
) -> dict[str, Any] | None:
    ranges_to_try: list[str | None] = [freshness]
    if freshness == "day":
        ranges_to_try.append("week")

    for time_range in ranges_to_try:
        payload: dict[str, Any] = {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": True,
            "topic": topic,
        }
        if time_range in {"day", "week", "month"}:
            payload["time_range"] = time_range
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(_TAVILY_ENDPOINT, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            logger.warning("Tavily search failed, falling back to RSS/ddgs", exc_info=True)
            return None

        raw_items = data.get("results", [])[: max_results * 2]
        if not raw_items and time_range == "day":
            continue

        now = datetime.now(UTC)
        enriched: list[dict[str, Any]] = []
        for item in raw_items:
            pub_raw = item.get("published_date") or ""
            pub_dt = _parse_published_at(pub_raw, now=now)
            enriched.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "published_at": pub_dt.isoformat() if pub_dt else str(pub_raw),
                    "content": str(item.get("content", ""))[:500],
                    "_ts": pub_dt,
                }
            )
        results = (
            _sort_and_format_results(enriched, max_results)
            if topic == "news"
            else [{k: v for k, v in it.items() if k != "_ts"} for it in enriched][:max_results]
        )
        return {
            "source": "tavily",
            "topic": topic,
            "answer": data.get("answer") or "",
            "results": results,
        }

    return None


async def search_ddgs_news(
    query: str,
    max_results: int,
    *,
    freshness: str | None = None,
    region: str | None = None,
) -> list[dict[str, Any]]:
    target_region = region or _detect_region(query)
    primary_tl = _freshness_to_timelimit(freshness) or "w"
    timelimits = [primary_tl] + (["w"] if primary_tl == "d" else [])

    def _run() -> list[dict[str, Any]]:
        now = datetime.now(UTC)
        for tl in timelimits:
            try:
                with DDGS() as ddgs:
                    raw = list(
                        ddgs.news(
                            query,
                            region=target_region,
                            timelimit=tl,
                            max_results=max_results,
                        )
                    )
            except Exception:
                logger.debug(
                    "DDGS news search failed for '%s' (timelimit=%s)",
                    query,
                    tl,
                    exc_info=True,
                )
                continue
            if raw:
                items: list[dict[str, Any]] = []
                for item in raw:
                    pub_raw = str(item.get("date", ""))
                    pub_dt = _parse_published_at(pub_raw, now=now)
                    items.append(
                        {
                            "title": str(item.get("title", "")),
                            "source": str(item.get("source", "")),
                            "url": str(item.get("url") or item.get("href") or ""),
                            "published_at": pub_dt.isoformat() if pub_dt else pub_raw,
                            "content": str(item.get("body", ""))[:500],
                            "_ts": pub_dt,
                        }
                    )
                return _sort_and_format_results(items, max_results)
        return []

    return await asyncio.to_thread(_run)


async def search_ddgs(
    query: str,
    max_results: int,
    *,
    freshness: str | None = None,
) -> dict[str, Any]:
    region = _detect_region(query)
    timelimit = _freshness_to_timelimit(freshness)

    def _run_ddgs() -> list[dict[str, str]]:
        raw: list[dict[str, Any]] = []
        try:
            with DDGS() as ddgs:
                if timelimit:
                    raw = list(
                        ddgs.text(
                            query,
                            region=region,
                            timelimit=timelimit,
                            max_results=max_results,
                        )
                    )
                    if not raw and timelimit == "d":
                        raw = list(
                            ddgs.text(
                                query,
                                region=region,
                                timelimit="w",
                                max_results=max_results,
                            )
                        )
                else:
                    raw = list(ddgs.text(query, max_results=max_results))
        except DDGSException:
            logger.info("DDGS search returned no results for query=%r", query)
            return []
        return [
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("href", "")),
                "content": str(item.get("body", ""))[:500],
            }
            for item in raw
        ]

    results = await asyncio.to_thread(_run_ddgs)
    return {"source": "duckduckgo", "results": results}
