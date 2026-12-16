from __future__ import annotations

import asyncio
import html
import ipaddress
import logging
import re
import socket
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
import trafilatura
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from app.core.config import normalize_user_language

logger = logging.getLogger(__name__)

_TAVILY_ENDPOINT = "https://api.tavily.com/search"
_GOOGLE_NEWS_RSS_SEARCH = "https://news.google.com/rss/search"
_GOOGLE_NEWS_RSS_NATION = "https://news.google.com/rss/headlines/section/topic/NATION"
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
}

_MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_FETCH_CHARS = 2600

_YOUTUBE_INNERTUBE_PLAYER = "https://www.youtube.com/youtubei/v1/player"
_YOUTUBE_OEMBED = "https://www.youtube.com/oembed"
_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_ANDROID_CLIENT: dict[str, str] = {
    "clientName": "ANDROID",
    "clientVersion": "20.10.38",
    "hl": "ru",
}
_YOUTUBE_ANDROID_UA = "com.google.android.youtube/20.10.38 (Linux; U; Android 14)"

_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_REL_AGE_RE = re.compile(r"^(\d+)\s*(m|min|h|hr|hrs|d|w|м|мин|ч|д)\b", re.IGNORECASE)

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


def _is_forbidden_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    cleaned_url = url.strip().strip("<>\"'»«")
    parsed = urlparse(cleaned_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only http/https URLs with a valid hostname are allowed")

    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or host.endswith(".local"):
        raise ValueError("Access to local/internal hosts is forbidden")

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_forbidden_ip(str(literal_ip)):
            raise ValueError("Access to private IP addresses is forbidden")
        return parsed.geturl()

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as dns_err:
        raise ValueError(f"Cannot resolve hostname: {host}") from dns_err
    for info in infos:
        resolved_ip = str(info[4][0])
        if _is_forbidden_ip(resolved_ip):
            raise ValueError("Resolved IP address is private or forbidden")

    return parsed.geturl()


def _clean_plain_text(raw: str | None) -> str:
    if not raw:
        return ""
    stripped = _HTML_TAG_RE.sub(" ", html.unescape(raw))
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _parse_published_at(
    raw: str | None,
    *,
    now: datetime | None = None,
) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    rel = _REL_AGE_RE.match(text)
    if rel:
        amount = int(rel.group(1))
        unit = rel.group(2).lower()
        ref = (now or datetime.now(UTC)).astimezone(UTC)
        if unit in {"m", "min", "м", "мин"}:
            return ref - timedelta(minutes=amount)
        if unit in {"h", "hr", "hrs", "ч"}:
            return ref - timedelta(hours=amount)
        if unit in {"d", "д"}:
            return ref - timedelta(days=amount)
        if unit == "w":
            return ref - timedelta(weeks=amount)

    iso_candidate = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(text)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except (TypeError, ValueError):
        return None


def _detect_region(query: str) -> str:
    return "ru-ru" if _CYRILLIC_RE.search(query) else "wt-wt"


def _freshness_to_timelimit(freshness: str | None) -> str | None:
    mapping = {"day": "d", "week": "w", "month": "m"}
    return mapping.get(freshness or "")


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-zа-яё0-9]+", "", title.lower())[:48]


def _sort_and_format_results(
    items: list[dict[str, Any]],
    limit: int,
    *,
    preserve_order: bool = False,
    dedup_by_title: bool = False,
) -> list[dict[str, Any]]:
    def _sort_key(item: dict[str, Any]) -> float:
        ts = item.get("_ts")
        return ts.timestamp() if isinstance(ts, datetime) else 0.0

    ordered = items if preserve_order else sorted(items, key=_sort_key, reverse=True)
    cleaned: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for item in ordered:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        title_key = _normalize_title_key(title)
        dedup_key = (title_key or url) if dedup_by_title else (url or title_key)
        if dedup_key and dedup_key in seen_keys:
            continue
        if dedup_key:
            seen_keys.add(dedup_key)
        copy = {k: v for k, v in item.items() if k != "_ts"}
        cleaned.append(copy)
        if len(cleaned) >= limit:
            break
    return cleaned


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
    match = _OG_IMAGE_PROP_FIRST_RE.search(
        html_text
    ) or _OG_IMAGE_CONTENT_FIRST_RE.search(html_text)
    if not match:
        return ""
    raw_url = html.unescape(match.group(1)).strip()
    if not raw_url:
        return ""
    resolved = urljoin(base_url, raw_url) if base_url else raw_url
    parsed = urlparse(resolved)
    return resolved if parsed.scheme in {"http", "https"} and parsed.hostname else ""


def _extract_rss_image_url(node: ET.Element) -> str:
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
    root = ET.fromstring(xml_bytes)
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


def extract_youtube_video_id(url: str) -> str | None:
    """Return the 11-char YouTube video ID from watch, shorts, embed, live, or youtu.be URLs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    for prefix in ("www.", "m.", "music."):
        if host.startswith(prefix):
            host = host[len(prefix) :]
            break

    candidate: str | None = None
    segments = [seg for seg in parsed.path.split("/") if seg]
    if host == "youtu.be":
        if segments:
            candidate = segments[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif len(segments) >= 2 and segments[0] in {"shorts", "embed", "live", "v"}:
            candidate = segments[1]

    if candidate and _YOUTUBE_VIDEO_ID_RE.match(candidate):
        return candidate
    return None


def _format_duration_seconds(raw_seconds: Any) -> str:
    try:
        total = int(raw_seconds)
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def _pick_youtube_caption_track(
    tracks: Sequence[dict[str, Any]],
    *,
    preferred_lang: str = "ru",
) -> dict[str, Any] | None:
    valid = [t for t in tracks if isinstance(t, dict) and t.get("baseUrl")]
    if not valid:
        return None

    pref = normalize_user_language(preferred_lang)

    def _priority(track: dict[str, Any]) -> tuple[int, int]:
        lang = str(track.get("languageCode") or "").lower()
        is_asr = str(track.get("kind") or "").lower() == "asr"
        is_pref = lang == pref or lang.startswith(f"{pref}-")
        is_ru = lang == "ru" or lang.startswith("ru-")
        is_en = lang == "en" or lang.startswith("en-")
        if is_pref and not is_asr:
            return (0, 0)
        if is_pref and is_asr:
            return (1, 0)
        if is_ru and not is_asr:
            return (2, 0)
        if is_ru and is_asr:
            return (3, 0)
        if is_en and not is_asr:
            return (4, 0)
        if is_en and is_asr:
            return (5, 0)
        if not is_asr:
            return (6, 0)
        return (7, 0)

    return min(valid, key=_priority)


def _parse_youtube_caption_xml(raw_xml: str) -> str:
    if not raw_xml or not raw_xml.strip():
        return ""
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError:
        return ""
    segments: list[str] = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1].lower()
        if tag not in {"text", "p"}:
            continue
        piece = _WHITESPACE_RE.sub(" ", html.unescape("".join(el.itertext()))).strip()
        if piece:
            segments.append(piece)
    return " ".join(segments)


def _is_trusted_youtube_caption_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        return False
    return (
        host == "youtube.com"
        or host.endswith(".youtube.com")
        or host == "googlevideo.com"
        or host.endswith(".googlevideo.com")
    )


class WebIntegration:
    def __init__(
        self,
        tavily_api_key: str = "",
        city_rss_urls: Sequence[str] | None = None,
        user_language: str = "ru",
    ) -> None:
        self._tavily_api_key = tavily_api_key.strip()
        self._city_rss_urls = [
            url.strip() for url in (city_rss_urls or ()) if url.strip()
        ]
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
        freshness = (
            "day" if clamped_days <= 2 else ("week" if clamped_days <= 7 else "month")
        )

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
        ranges_to_try: list[str | None] = [freshness]
        if freshness == "day":
            ranges_to_try.append("week")

        for time_range in ranges_to_try:
            payload: dict[str, Any] = {
                "api_key": self._tavily_api_key,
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
                logger.warning(
                    "Tavily search failed, falling back to RSS/ddgs", exc_info=True
                )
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
                else [{k: v for k, v in it.items() if k != "_ts"} for it in enriched][
                    :max_results
                ]
            )
            return {
                "source": "tavily",
                "topic": topic,
                "answer": data.get("answer") or "",
                "results": results,
            }

        return None

    async def _search_google_news_rss(
        self,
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
        except ET.ParseError:
            logger.info("Google News RSS returned non-XML response for '%s'", query)
            return []

        cutoff = now - timedelta(days=days + 1)
        fresh = [
            item for item in parsed if item.get("_ts") is None or item["_ts"] >= cutoff
        ]
        return _sort_and_format_results(fresh, max_results)

    async def _search_ddgs_news(
        self,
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
                                "published_at": pub_dt.isoformat()
                                if pub_dt
                                else pub_raw,
                                "content": str(item.get("body", ""))[:500],
                                "_ts": pub_dt,
                            }
                        )
                    return _sort_and_format_results(items, max_results)
            return []

        return await asyncio.to_thread(_run)

    async def _search_ddgs(
        self,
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

    async def fetch_rss_feed(
        self,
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
        self,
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
        self,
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
        self,
        city: str,
        *,
        max_age_hours: int = 36,
        per_section: int = 16,
        enrich: bool = False,
        max_enrich_per_section: int = 8,
    ) -> dict[str, list[dict[str, Any]]]:
        now = datetime.now(UTC)

        async def _collect_feeds(
            feeds: Sequence[tuple[str, str]],
        ) -> list[dict[str, Any]]:
            raw_buckets = await asyncio.gather(
                *(
                    self.fetch_rss_feed(url, source_name=name, limit=per_section)
                    for name, url in feeds
                ),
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

            city_feeds: list[tuple[str, str]] = [
                ("", url) for url in self._city_rss_urls
            ]

            async def _safe_search() -> dict[str, Any]:
                try:
                    return await self.search_news(
                        clean_city,
                        max_results=per_section,
                        days=2,
                        language=self._user_language,
                    )
                except Exception:
                    logger.warning(
                        "City news fetch failed for '%s'", clean_city, exc_info=True
                    )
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
            city_stem = (
                clean_city.lower()[:5] if len(clean_city) >= 5 else clean_city.lower()
            )

            combined: list[dict[str, Any]] = []
            for item in [*rss_items, *raw_search]:
                pub_dt = _parse_published_at(
                    str(item.get("published_at") or ""), now=now
                )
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
                "hl=ru&gl=RU&ceid=RU:ru"
                if self._user_language == "ru"
                else "hl=en-US&gl=US&ceid=US:en"
            )
            fallback_ru = await self.fetch_rss_feed(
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
                self.enrich_news_items(world_items, max_items=max_enrich_per_section),
                self.enrich_news_items(russia_items, max_items=max_enrich_per_section),
                self.enrich_news_items(city_items, max_items=max_enrich_per_section),
            )

        return {
            "world": world_items,
            "russia": russia_items,
            "city": city_items,
        }

    async def _fetch_youtube_video(self, video_id: str) -> dict[str, Any]:
        canonical_url = f"https://www.youtube.com/watch?v={video_id}"
        title = ""
        author = ""
        duration = ""
        description = ""
        caption_lang = ""
        transcript = ""

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            try:
                player_resp = await client.post(
                    _YOUTUBE_INNERTUBE_PLAYER,
                    json={
                        "videoId": video_id,
                        "context": {
                            "client": {
                                **_YOUTUBE_ANDROID_CLIENT,
                                "hl": self._user_language,
                            }
                        },
                    },
                    headers={"User-Agent": _YOUTUBE_ANDROID_UA},
                )
                if player_resp.status_code == 200:
                    payload = player_resp.json()
                    vd = payload.get("videoDetails") or {}
                    title = _WHITESPACE_RE.sub(" ", str(vd.get("title") or "")).strip()
                    author = _WHITESPACE_RE.sub(
                        " ", str(vd.get("author") or "")
                    ).strip()
                    duration = _format_duration_seconds(vd.get("lengthSeconds"))
                    description = _WHITESPACE_RE.sub(
                        " ", str(vd.get("shortDescription") or "")
                    ).strip()

                    tracks = (payload.get("captions") or {}).get(
                        "playerCaptionsTracklistRenderer", {}
                    ).get("captionTracks") or []
                    track = _pick_youtube_caption_track(
                        tracks, preferred_lang=self._user_language
                    )
                    if track is not None:
                        base_url = str(track.get("baseUrl") or "")
                        caption_lang = str(track.get("languageCode") or "")
                        if _is_trusted_youtube_caption_url(base_url):
                            cap_resp = await client.get(base_url)
                            if cap_resp.status_code == 200:
                                transcript = _parse_youtube_caption_xml(cap_resp.text)
            except Exception:
                logger.debug(
                    "YouTube InnerTube fetch failed for video_id=%s",
                    video_id,
                    exc_info=True,
                )

            if not title:
                try:
                    oembed_resp = await client.get(
                        _YOUTUBE_OEMBED,
                        params={"url": canonical_url, "format": "json"},
                    )
                    if oembed_resp.status_code == 200:
                        oembed = oembed_resp.json()
                        title = _WHITESPACE_RE.sub(
                            " ", str(oembed.get("title") or "")
                        ).strip()
                        if not author:
                            author = _WHITESPACE_RE.sub(
                                " ", str(oembed.get("author_name") or "")
                            ).strip()
                except Exception:
                    logger.debug(
                        "YouTube oEmbed fallback failed for video_id=%s",
                        video_id,
                        exc_info=True,
                    )

        parts: list[str] = []
        if title:
            parts.append(f"YouTube видео: {title}")
        if author:
            parts.append(f"Канал: {author}")
        if duration:
            parts.append(f"Длительность: {duration}")
        if description:
            desc_preview = (
                f"{description[:400].rstrip()}…"
                if len(description) > 400
                else description
            )
            parts.append(f"Описание: {desc_preview}")

        if transcript:
            if len(transcript) > 1600:
                transcript = f"{transcript[:1600].rstrip()}…[truncated]"
            lang_label = caption_lang or "auto"
            parts.append(f"Субтитры ({lang_label}): {transcript}")
        elif parts:
            parts.append(
                "Субтитры: недоступны (видео без речи или субтитры отключены). "
                "Ответь на основе названия и описания и НЕ пытайся повторно открывать это видео через другие сервисы."
            )
        else:
            parts.append(
                "Не удалось получить метаданные и субтитры YouTube-видео "
                "(возможно, оно удалено или скрыто). НЕ пытайся повторно открывать это видео через другие сервисы."
            )

        content = "\n".join(parts)
        if len(content) > _MAX_FETCH_CHARS:
            content = f"{content[:_MAX_FETCH_CHARS].rstrip()}…[truncated]"

        return {
            "url": canonical_url,
            "content": content,
        }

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
