from __future__ import annotations

import asyncio
import html
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element

from app.integrations.web.common import (
    _BROWSER_HEADERS,
    _CYRILLIC_RE,
    _MAX_FETCH_BYTES,
    _WHITESPACE_RE,
    _clean_plain_text,
    _normalize_title_key,
    _parse_published_at,
    _sort_and_format_results,
    _validate_public_url,
)

logger = logging.getLogger(__name__)

_GOOGLE_NEWS_RSS_SEARCH = "https://news.google.com/rss/search"
_GOOGLE_NEWS_RSS_NATION = "https://news.google.com/rss/headlines/section/topic/NATION"

_WORLD_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("Коммерсантъ Мир", "https://www.kommersant.ru/RSS/section-world.xml"),
    ("DW", "https://rss.dw.com/xml/rss-ru-all"),
    ("BBC Русская служба", "https://feeds.bbci.co.uk/russian/rss.xml"),
)

_RUSSIA_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("Коммерсантъ", "https://www.kommersant.ru/RSS/main.xml"),
    ("РБК", "https://rssexport.rbc.ru/rbcnews/news/30/full.rss"),
    ("Интерфакс", "https://www.interfax.ru/rss.asp"),
    ("ТАСС", "https://tass.ru/rss/v2.xml"),
)

_IMAGE_EXT_RE = re.compile(r"\.(jpe?g|png|webp)(\?|$)", re.IGNORECASE)
_OG_IMAGE_PROP_FIRST_RE = re.compile(
    r'<meta\s+[^>]*?(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]*?content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_OG_IMAGE_CONTENT_FIRST_RE = re.compile(
    r'<meta\s+[^>]*?content=["\']([^"\']+)["\'][^>]*?(?:property|name)=["\'](?:og:image|twitter:image)["\']',
    re.IGNORECASE,
)


def _extract_og_image(html_text: str, base_url: str = "") -> str:
    match = _OG_IMAGE_PROP_FIRST_RE.search(html_text) or _OG_IMAGE_CONTENT_FIRST_RE.search(
        html_text
    )
    if not match:
        return ""
    raw_url = html.unescape(match.group(1)).strip()
    if not raw_url:
        return ""
    resolved = urljoin(base_url, raw_url) if base_url else raw_url
    parsed = urlparse(resolved)
    return resolved if parsed.scheme in {"http", "https"} and parsed.hostname else ""


def _extract_rss_image_url(node: Element) -> str:
    for el in node.iter():
        tag = el.tag.lower()
        if not ("enclosure" in tag or "thumbnail" in tag or "content" in tag):
            continue
        url = (el.attrib.get("url") or el.attrib.get("href") or "").strip()
        if not url:
            continue
        mime = (el.attrib.get("type") or "").lower()
        medium = (el.attrib.get("medium") or "").lower()
        if (
            mime.startswith("image/")
            or medium == "image"
            or "thumbnail" in tag
            or _IMAGE_EXT_RE.search(url)
        ):
            parsed = urlparse(url)
            if parsed.scheme in {"http", "https"} and parsed.hostname:
                return url
    return ""


def _parse_rss_xml(
    xml_bytes: bytes,
    *,
    default_source: str = "",
    limit: int = 20,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    root = DefusedET.fromstring(xml_bytes)
    channel_title = _clean_plain_text(root.findtext("./channel/title"))
    fallback_source = default_source or channel_title
    channel_items = root.findall("./channel/item")
    parsed: list[dict[str, Any]] = []
    ref_now = now or datetime.now(UTC)

    for node in channel_items:
        raw_title = _clean_plain_text(node.findtext("title"))
        link = (node.findtext("link") or "").strip()
        if not raw_title or not link:
            continue

        source = _clean_plain_text(node.findtext("source")) or fallback_source
        title = raw_title
        if source and title.endswith(f" - {source}"):
            title = title[: -(len(source) + 3)].strip()

        pub_dt = _parse_published_at(node.findtext("pubDate"), now=ref_now)
        desc = _clean_plain_text(node.findtext("description"))
        if desc and _normalize_title_key(desc) == _normalize_title_key(raw_title):
            desc = ""
        if len(desc) > 280:
            desc = f"{desc[:280].rstrip()}…"

        parsed.append(
            {
                "title": title,
                "url": link,
                "source": source,
                "published_at": pub_dt.isoformat() if pub_dt else "",
                "content": desc,
                "image_url": _extract_rss_image_url(node),
                "_ts": pub_dt,
            }
        )
        if len(parsed) >= limit * 3:
            break

    return parsed


def _filter_recent_interleaved(
    buckets: list[list[dict[str, Any]]],
    *,
    now: datetime,
    max_age_hours: int,
    limit: int,
) -> list[dict[str, Any]]:
    cutoff = now.astimezone(UTC) - timedelta(hours=max_age_hours)
    fresh_buckets: list[list[dict[str, Any]]] = []
    for bucket in buckets:
        recent = [
            item
            for item in bucket
            if isinstance(item.get("_ts"), datetime) and item["_ts"] >= cutoff
        ]
        recent.sort(
            key=lambda it: (bool(str(it.get("content") or "").strip()), it["_ts"]),
            reverse=True,
        )
        if recent:
            fresh_buckets.append(recent)

    merged: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    idx = 0
    while len(merged) < limit and fresh_buckets:
        added_this_round = False
        for bucket in fresh_buckets:
            if idx < len(bucket):
                item = bucket[idx]
                key = _normalize_title_key(str(item.get("title", "")))
                if key and key not in seen_titles:
                    seen_titles.add(key)
                    merged.append({k: v for k, v in item.items() if k != "_ts"})
                    if len(merged) >= limit:
                        break
                added_this_round = True
        if not added_this_round:
            break
        idx += 1

    return merged


async def search_google_news_rss(
    query: str,
    max_results: int,
    *,
    days: int = 2,
    is_ru: bool | None = None,
) -> list[dict[str, Any]]:
    use_ru = bool(_CYRILLIC_RE.search(query)) if is_ru is None else is_ru
    params = {
        "q": f"{query} when:{days}d",
        "hl": "ru" if use_ru else "en-US",
        "gl": "RU" if use_ru else "US",
        "ceid": "RU:ru" if use_ru else "US:en",
    }
    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            follow_redirects=True,
            headers=_BROWSER_HEADERS,
        ) as client:
            resp = await client.get(_GOOGLE_NEWS_RSS_SEARCH, params=params)
            resp.raise_for_status()
    except Exception:
        logger.info("Google News RSS search failed for '%s'", query, exc_info=True)
        return []

    now = datetime.now(UTC)
    try:
        parsed = _parse_rss_xml(resp.content, limit=max_results, now=now)
    except (DefusedET.ParseError, DefusedXmlException):
        logger.info("Google News RSS returned non-XML response for '%s'", query)
        return []

    cutoff = now - timedelta(days=days + 1)
    fresh = [item for item in parsed if item.get("_ts") is None or item["_ts"] >= cutoff]
    return _sort_and_format_results(fresh, max_results)


async def fetch_rss_feed(
    url: str,
    *,
    source_name: str = "",
    limit: int = 15,
) -> list[dict[str, Any]]:
    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            follow_redirects=True,
            headers=_BROWSER_HEADERS,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
        return _parse_rss_xml(
            resp.content,
            default_source=source_name,
            limit=limit,
            now=datetime.now(UTC),
        )
    except Exception:
        logger.info("RSS fetch failed for '%s'", url, exc_info=True)
        return []


async def enrich_news_items(
    items: list[dict[str, Any]],
    *,
    max_items: int = 5,
    max_chars: int = 600,
) -> list[dict[str, Any]]:
    if not items or max_items <= 0:
        return items

    enriched = [dict(item) for item in items]
    targets = enriched[:max_items]
    sem = asyncio.Semaphore(8)

    async with httpx.AsyncClient(
        timeout=6.0,
        follow_redirects=True,
        headers=_BROWSER_HEADERS,
    ) as client:

        async def _enrich_one(item: dict[str, Any]) -> None:
            url = str(item.get("url") or "").strip()
            if not url or "news.google.com/rss/articles/" in url:
                return
            try:
                safe_url = await asyncio.to_thread(_validate_public_url, url)
            except ValueError:
                return

            async with sem:
                try:
                    resp = await client.get(safe_url)
                    resp.raise_for_status()
                except Exception:
                    return

            content_type = resp.headers.get("content-type", "").lower()
            if content_type and "html" not in content_type:
                return

            html_body = resp.content[:_MAX_FETCH_BYTES].decode(
                resp.encoding or "utf-8", errors="replace"
            )
            if not item.get("image_url"):
                og_img = _extract_og_image(html_body, str(resp.url))
                if og_img:
                    item["image_url"] = og_img

            extracted = await asyncio.to_thread(
                lambda: (
                    trafilatura.extract(
                        html_body,
                        include_links=False,
                        include_comments=False,
                    )
                    or ""
                )
            )
            clean_extracted = _WHITESPACE_RE.sub(" ", extracted).strip()
            if len(clean_extracted) > len(str(item.get("content") or "")):
                if len(clean_extracted) > max_chars:
                    clean_extracted = f"{clean_extracted[:max_chars].rstrip()}…"
                item["content"] = clean_extracted

        await asyncio.gather(*(_enrich_one(item) for item in targets))

    return enriched


async def download_images(
    urls: Sequence[str],
    *,
    max_bytes: int = 3 * 1024 * 1024,
) -> dict[str, bytes]:
    unique_urls = list(dict.fromkeys(u.strip() for u in urls if u.strip()))
    if not unique_urls:
        return {}

    sem = asyncio.Semaphore(6)
    downloaded: dict[str, bytes] = {}

    async with httpx.AsyncClient(
        timeout=6.0,
        follow_redirects=True,
        headers=_BROWSER_HEADERS,
    ) as client:

        async def _fetch_img(url: str) -> None:
            try:
                safe_url = await asyncio.to_thread(_validate_public_url, url)
            except ValueError:
                return

            async with sem:
                try:
                    resp = await client.get(safe_url)
                    resp.raise_for_status()
                except Exception:
                    return

            ctype = resp.headers.get("content-type", "").lower()
            if ctype and not ctype.startswith("image/"):
                return
            if resp.content and len(resp.content) <= max_bytes:
                downloaded[url] = resp.content

        await asyncio.gather(*(_fetch_img(u) for u in unique_urls))

    return downloaded


async def fetch_news_digest(
    city: str,
    *,
    city_rss_urls: Sequence[str] = (),
    user_language: str = "ru",
    max_age_hours: int = 36,
    per_section: int = 16,
    enrich: bool = False,
    max_enrich_per_section: int = 8,
    rss_fetcher: Callable[..., Awaitable[list[dict[str, Any]]]] = fetch_rss_feed,
    news_searcher: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    enricher: Callable[..., Awaitable[list[dict[str, Any]]]] = enrich_news_items,
) -> dict[str, list[dict[str, Any]]]:
    now = datetime.now(UTC)

    async def _collect_feeds(
        feeds: Sequence[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        raw_buckets = await asyncio.gather(
            *(rss_fetcher(url, source_name=name, limit=per_section) for name, url in feeds),
            return_exceptions=True,
        )
        buckets = [b for b in raw_buckets if isinstance(b, list) and b]
        items = _filter_recent_interleaved(
            buckets,
            now=now,
            max_age_hours=max_age_hours,
            limit=per_section,
        )
        if len(items) < 4:
            items = _filter_recent_interleaved(
                buckets,
                now=now,
                max_age_hours=72,
                limit=per_section,
            )
        return items

    async def _collect_city(target_city: str) -> list[dict[str, Any]]:
        clean_city = target_city.strip(" \t\r\n'’\"")
        if not clean_city:
            return []

        city_feeds: list[tuple[str, str]] = [("", url) for url in city_rss_urls]

        async def _safe_search() -> dict[str, Any]:
            if news_searcher is None:
                return {}
            try:
                return await news_searcher(
                    clean_city,
                    max_results=per_section,
                    days=2,
                    language=user_language,
                )
            except Exception:
                logger.warning("City news fetch failed for '%s'", clean_city, exc_info=True)
                return {}

        if city_feeds:
            search_res, rss_items = await asyncio.gather(
                _safe_search(),
                _collect_feeds(city_feeds),
            )
        else:
            search_res = await _safe_search()
            rss_items = []

        cutoff = now - timedelta(hours=72)
        raw_search = list(search_res.get("results") or [])
        city_stem = clean_city.lower()[:5] if len(clean_city) >= 5 else clean_city.lower()

        combined: list[dict[str, Any]] = []
        for item in [*rss_items, *raw_search]:
            pub_dt = _parse_published_at(str(item.get("published_at") or ""), now=now)
            if pub_dt is not None and pub_dt < cutoff:
                continue
            copy = dict(item)
            copy["_ts"] = pub_dt
            combined.append(copy)

        def _city_rank(item: dict[str, Any]) -> tuple[bool, bool, float]:
            text = f"{item.get('title', '')} {item.get('content', '')}".lower()
            is_exact = bool(city_stem and city_stem in text)
            has_desc = bool(str(item.get("content") or "").strip())
            ts = item.get("_ts")
            return (
                is_exact,
                has_desc,
                ts.timestamp() if isinstance(ts, datetime) else 0.0,
            )

        combined.sort(key=_city_rank, reverse=True)
        return _sort_and_format_results(
            combined,
            per_section,
            preserve_order=True,
            dedup_by_title=True,
        )

    world_items, russia_items, city_items = await asyncio.gather(
        _collect_feeds(_WORLD_RSS_FEEDS),
        _collect_feeds(_RUSSIA_RSS_FEEDS),
        _collect_city(city),
    )

    if not russia_items:
        fallback_params = (
            "hl=ru&gl=RU&ceid=RU:ru" if user_language == "ru" else "hl=en-US&gl=US&ceid=US:en"
        )
        fallback_ru = await rss_fetcher(
            f"{_GOOGLE_NEWS_RSS_NATION}?{fallback_params}",
            limit=per_section,
        )
        russia_items = _filter_recent_interleaved(
            [fallback_ru] if fallback_ru else [],
            now=now,
            max_age_hours=72,
            limit=per_section,
        )

    if enrich:
        world_items, russia_items, city_items = await asyncio.gather(
            enricher(world_items, max_items=max_enrich_per_section),
            enricher(russia_items, max_items=max_enrich_per_section),
            enricher(city_items, max_items=max_enrich_per_section),
        )

    return {
        "world": world_items,
        "russia": russia_items,
        "city": city_items,
    }
