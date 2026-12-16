from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from openai import APIStatusError, RateLimitError

from app.core.config import normalize_user_language
from app.integrations.weather import (
    WeatherIntegration,
    _fmt_num,
    _is_precip_wmo,
    build_outfit_advice,
    build_precip_outlook,
)
from app.integrations.web import (
    _CYRILLIC_RE,
    WebIntegration,
    _normalize_title_key,
    _parse_published_at,
)
from app.services.assistant_service import LLMClientProtocol
from app.services.newspaper_renderer import (
    HourlySlotData,
    NewsCardItem,
    NewspaperIssueData,
    NewspaperRenderer,
    OverviewCardData,
    OverviewWeatherData,
    briefing_edition_label,
)
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService

logger = logging.getLogger(__name__)

_MAX_NEWS_PER_SECTION = 8


def _briefing_language_instruction(lang_code: str) -> tuple[str, str]:
    if lang_code == "ru":
        return (
            '- ЯЗЫК ВЫВОДА: пиши ВСЕ поля ("title", "summary", "source") СТРОГО на '
            "русском языке. Если исходный материал на английском или другом языке — "
            "переведи заголовок и выжимку на естественный русский язык. "
            "Запрещено отвечать на английском.",
            "[Требование: пиши ВСЕ title и summary строго на русском языке.]",
        )
    if lang_code == "en":
        return (
            '- OUTPUT LANGUAGE: write ALL "title" and "summary" fields strictly in '
            "English. Translate non-English articles into natural English.",
            "[Requirement: write ALL title and summary fields strictly in English.]",
        )
    return (
        f'- OUTPUT LANGUAGE: write ALL "title" and "summary" fields strictly in '
        f"language '{lang_code}'. Translate foreign articles into '{lang_code}'.",
        f"[Requirement: write ALL title and summary fields strictly in '{lang_code}'.]",
    )


def _is_cyrillic_digest(parsed: dict[str, list[dict[str, Any]]]) -> bool:
    items = [
        item
        for key in ("world", "russia", "city")
        for item in (parsed.get(key) or [])
        if isinstance(item, dict) and (item.get("title") or item.get("summary"))
    ]
    if not items:
        return True
    cyr_count = sum(
        1
        for item in items
        if _CYRILLIC_RE.search(f"{item.get('title') or ''} {item.get('summary') or ''}")
    )
    return cyr_count > 0 and cyr_count * 2 >= len(items)


def _item_has_cyrillic(item: dict[str, Any]) -> bool:
    return bool(
        _CYRILLIC_RE.search(
            f"{item.get('title') or ''} {item.get('content') or ''} {item.get('summary') or ''}"
        )
    )


@dataclass(slots=True)
class SharedBriefingContext:
    weather_line: str = ""
    weather_overview: OverviewWeatherData | None = None
    city_name: str = ""
    news_sections: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    images: dict[str, bytes] = field(default_factory=dict)


@dataclass(slots=True)
class BriefingPackage:
    summary_html: str
    overview_page: tuple[str, bytes] | None = None
    pages: list[tuple[str, bytes]] = field(default_factory=list)
    news_html: str = ""
    html_fallback: str = ""


def _weather_data_to_overview(data: dict[str, Any]) -> OverviewWeatherData | None:
    if data.get("status") != "ok":
        return None
    cur = data.get("current") or {}
    daily = data.get("daily") or []
    today = daily[0] if daily else None
    hourly = data.get("hourly_next_24h") or []

    day_range = ""
    day_cond = ""
    if today is not None:
        t_min = _fmt_num(today.get("temp_min_c"))
        t_max = _fmt_num(today.get("temp_max_c"))
        if t_min and t_max:
            day_range = f"{t_min}…{t_max}°C"
        raw_dc = str(today.get("condition") or "").strip()
        if raw_dc and raw_dc != "неизвестно":
            day_cond = raw_dc

    precip_summary, has_precip = build_precip_outlook(cur, today, hourly)
    if _is_precip_wmo(cur.get("weather_code")):
        has_precip = True

    wind_ms = cur.get("wind_ms")
    gusts_ms = cur.get("wind_gusts_ms")
    gusts_str = ""
    if (
        isinstance(gusts_ms, int | float)
        and isinstance(wind_ms, int | float)
        and gusts_ms >= wind_ms + 2
    ):
        gusts_str = _fmt_num(gusts_ms)

    slots: list[HourlySlotData] = []
    for slot in hourly[:5]:
        t_str = str(slot.get("time") or "").strip()
        s_temp = _fmt_num(slot.get("temp_c"))
        if not t_str or not s_temp:
            continue
        slots.append(
            HourlySlotData(
                time=t_str,
                temp_c=s_temp,
                condition=str(slot.get("condition") or "").strip(),
                is_precip=_is_precip_wmo(slot.get("weather_code"))
                or (slot.get("precipitation_mm") or 0) > 0
                or (slot.get("precip_prob_pct") or 0) >= 50,
            )
        )

    outfit_info = data.get("outfit_advice")
    if isinstance(outfit_info, dict) and outfit_info.get("text"):
        outfit_tag = str(outfit_info.get("tag") or "")
        outfit_text = str(outfit_info.get("text") or "")
    else:
        outfit_tag, outfit_text = build_outfit_advice(data)

    return OverviewWeatherData(
        city=str(data.get("city") or ""),
        temp_c=_fmt_num(cur.get("temp_c")),
        feels_like_c=_fmt_num(cur.get("feels_like_c")),
        condition=str(cur.get("condition") or ""),
        wind_ms=_fmt_num(wind_ms),
        wind_gusts_ms=gusts_str,
        humidity_pct=_fmt_num(cur.get("humidity_pct")),
        day_range_c=day_range,
        day_condition=day_cond,
        precip_summary=precip_summary,
        has_precip=has_precip,
        hourly_slots=slots,
        outfit_tag=outfit_tag,
        outfit_advice=outfit_text,
    )


def _parse_digest_json(raw_text: str) -> dict[str, list[dict[str, Any]]] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    parsed: dict[str, list[dict[str, Any]]] = {}
    for key in ("world", "russia", "city"):
        raw_list = payload.get(key)
        if not isinstance(raw_list, list):
            parsed[key] = []
            continue
        parsed[key] = [item for item in raw_list if isinstance(item, dict)]
    return parsed


class BriefingService:
    """Builds the daily weather, reminders, tasks, and fresh news briefing."""

    def __init__(
        self,
        reminder_service: ReminderService,
        task_service: TaskService,
        weather_integration: WeatherIntegration | None = None,
        web_integration: WebIntegration | None = None,
        llm_client: LLMClientProtocol | None = None,
        timezone_name: str = "Europe/Moscow",
        default_city: str = "Moscow",
        renderer: NewspaperRenderer | None = None,
        user_language: str = "ru",
    ) -> None:
        self._reminder_service = reminder_service
        self._task_service = task_service
        self._weather = weather_integration
        self._web = web_integration
        self._llm = llm_client
        self._tz = self._resolve_timezone(timezone_name)
        self._default_city = default_city
        self._renderer = renderer or NewspaperRenderer()
        self._user_language = normalize_user_language(user_language)

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return UTC

    def current_local_time(self) -> datetime:
        return datetime.now(self._tz)

    def _format_local_pub(self, raw_pub: str) -> str:
        dt = _parse_published_at(raw_pub)
        if dt is None:
            return ""
        local_dt = dt.astimezone(self._tz)
        if ":" not in raw_pub:
            return local_dt.strftime("%d.%m")
        return local_dt.strftime("%d.%m %H:%M")

    def _render_llm_news_input(
        self,
        city_name: str,
        news_data: dict[str, list[dict[str, Any]]],
        *,
        max_items_per_section: int = 10,
        max_snippet_chars: int = 260,
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        sections = (
            ("world", "w", f"В мире ({city_name} не путать)"),
            ("russia", "r", "В России"),
            ("city", "c", city_name),
        )
        blocks: list[str] = []
        ref_map: dict[str, dict[str, Any]] = {}
        for key, prefix, heading in sections:
            items = news_data.get(key) or []
            lines = [f"### {key}: {heading}"]
            if not items:
                lines.append("(нет свежих материалов)")
            else:
                for idx, item in enumerate(items[:max_items_per_section], start=1):
                    ref = f"{prefix}{idx}"
                    ref_map[ref] = item
                    src = str(item.get("source") or "Источник").strip()
                    when = self._format_local_pub(str(item.get("published_at") or ""))
                    meta = f"{src}, {when}" if when else src
                    title = str(item.get("title") or "").strip()
                    raw_summary = str(item.get("content") or "").strip()
                    if len(raw_summary) > max_snippet_chars:
                        summary = f"{raw_summary[:max_snippet_chars].rstrip()}…"
                    else:
                        summary = raw_summary
                    detail = f" — {summary}" if summary else " (только заголовок)"
                    lines.append(f"[{ref}] [{meta}] {title}{detail}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks), ref_map

    def _build_metadata_lookup(
        self,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
        by_url: dict[str, tuple[str, str]] = {}
        by_title: dict[str, tuple[str, str]] = {}
        for key in ("world", "russia", "city"):
            for item in news_data.get(key) or []:
                url = str(item.get("url") or "").strip()
                date_str = self._format_local_pub(str(item.get("published_at") or ""))
                img_url = str(item.get("image_url") or "").strip()
                tkey = _normalize_title_key(str(item.get("title") or ""))
                meta = (date_str, img_url)
                if url:
                    by_url[url] = meta
                if tkey and tkey not in by_title:
                    by_title[tkey] = meta
        return by_url, by_title

    async def _curate_news_sections(
        self,
        now: datetime,
        city_name: str,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        if not any(news_data.get(key) for key in ("world", "russia", "city")):
            return {}

        by_url, by_title = self._build_metadata_lookup(news_data)
        curated: dict[str, list[dict[str, Any]]] | None = None
        ref_map: dict[str, dict[str, Any]] = {}

        if self._llm is not None:
            lang_rule, user_lang_reminder = _briefing_language_instruction(
                self._user_language
            )
            system_prompt = (
                f"Ты редактор газеты Kortex Daily на {now.strftime('%d.%m.%Y')}.\n"
                "Верни ТОЛЬКО валидный JSON вида:\n"
                "{\n"
                '  "world": [{"ref": "w1", "title": "...", "date": "07.12 18:45", "summary": "...", "source": "BBC"}],\n'
                '  "russia": [...],\n'
                '  "city": [...]\n'
                "}\n\n"
                "Правила:\n"
                f"{lang_rule}\n"
                "- В каждом разделе (world, russia, city) отбери 6–7 самых важных, "
                "разнообразных и свежих новостей строго по фактам из списка (без жёлтой "
                "прессы, рекламы и дублей; если свежих достойных материалов меньше — "
                "бери сколько есть, ничего не выдумывай).\n"
                "- Пользователь НЕ открывает ссылки: выжимка должна полностью раскрывать суть "
                "(что именно решили/ответили, цифры, даты). БЕЗ тизеров и воды.\n"
                f"- В city ({city_name}) ставь события этого города/края, не соседних регионов.\n"
                "- ref: точный код (w1, r2 и т.д.); date: ДД.ММ ЧЧ:ММ; title: 4–8 слов; "
                "summary: 2 предложения (~130–200 символов) без ссылок и emoji."
            )

            budgets = ((10, 260), (8, 180), (6, 120))
            for max_per_sec, max_chars in budgets:
                raw_feed_text, ref_map = self._render_llm_news_input(
                    city_name,
                    news_data,
                    max_items_per_section=max_per_sec,
                    max_snippet_chars=max_chars,
                )
                user_prompt = f"{raw_feed_text}\n\n{user_lang_reminder}"
                try:
                    completion = await self._llm.chat_completion(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        tools=None,
                        temperature=0.3,
                        response_format={"type": "json_object"},
                    )
                    parsed = _parse_digest_json(completion.content or "")
                    if parsed and any(parsed.values()):
                        if self._user_language == "ru" and not _is_cyrillic_digest(
                            parsed
                        ):
                            logger.warning(
                                "Briefing LLM output was not in Russian despite USER_LANGUAGE=ru; retrying translation"
                            )
                            try:
                                retry_completion = await self._llm.chat_completion(
                                    messages=[
                                        {"role": "system", "content": system_prompt},
                                        {"role": "user", "content": user_prompt},
                                        {
                                            "role": "assistant",
                                            "content": completion.content or "",
                                        },
                                        {
                                            "role": "user",
                                            "content": (
                                                "Ты написал новости не на русском языке. "
                                                "Перепиши ВСЕ поля title и summary строго "
                                                "НА РУССКОМ ЯЗЫКЕ в том же JSON-формате."
                                            ),
                                        },
                                    ],
                                    tools=None,
                                    temperature=0.2,
                                    response_format={"type": "json_object"},
                                )
                                retried = _parse_digest_json(
                                    retry_completion.content or ""
                                )
                                if retried and any(retried.values()):
                                    parsed = retried
                            except Exception:
                                logger.warning(
                                    "Briefing Russian translation retry failed",
                                    exc_info=True,
                                )
                        curated = parsed
                    break
                except (RateLimitError, APIStatusError) as exc:
                    if (
                        getattr(exc, "status_code", None) == 413
                        and (
                            max_per_sec,
                            max_chars,
                        )
                        != budgets[-1]
                    ):
                        logger.warning(
                            "Briefing prompt exceeded model limit (413), retrying with compact digest"
                        )
                        continue
                    logger.warning(
                        "LLM news curation failed, falling back to RSS items",
                        exc_info=True,
                    )
                    break
                except Exception:
                    logger.warning(
                        "LLM news curation failed, falling back to RSS items",
                        exc_info=True,
                    )
                    break

        if curated is None:
            curated = {
                key: [
                    {
                        "title": str(it.get("title") or "").strip(),
                        "date": self._format_local_pub(
                            str(it.get("published_at") or "")
                        ),
                        "summary": str(it.get("content") or "").strip(),
                        "source": str(it.get("source") or "Источник").strip(),
                        "url": str(it.get("url") or "").strip(),
                        "image_url": str(it.get("image_url") or "").strip(),
                    }
                    for it in (news_data.get(key) or [])[:_MAX_NEWS_PER_SECTION]
                ]
                for key in ("world", "russia", "city")
            }

        # Attach verified dates and image URLs from original scraped items
        normalized: dict[str, list[dict[str, Any]]] = {}
        for key in ("world", "russia", "city"):
            items_out: list[dict[str, Any]] = []
            for raw in curated.get(key) or []:
                title = str(raw.get("title") or "").strip()
                if not title:
                    continue
                summary = str(raw.get("summary") or "").strip()
                source = str(raw.get("source") or "Источник").strip()
                ref = str(raw.get("ref") or "").strip()
                ref_item = ref_map.get(ref)
                if (
                    self._user_language == "ru"
                    and ref_item is not None
                    and _item_has_cyrillic(ref_item)
                    and not _CYRILLIC_RE.search(f"{title} {summary}")
                ):
                    title = str(ref_item.get("title") or "").strip() or title
                    summary = str(ref_item.get("content") or "").strip() or summary
                    source = str(ref_item.get("source") or source).strip()
                if ref_item is not None:
                    ref_date = self._format_local_pub(
                        str(ref_item.get("published_at") or "")
                    )
                    meta: tuple[str, str] | None = (
                        ref_date,
                        str(ref_item.get("image_url") or "").strip(),
                    )
                else:
                    url = str(raw.get("url") or "").strip()
                    meta = by_url.get(url) or by_title.get(_normalize_title_key(title))
                date_str = (meta[0] if meta and meta[0] else "") or str(
                    raw.get("date") or ""
                ).strip()
                img_url = str(raw.get("image_url") or "").strip() or (
                    meta[1] if meta else ""
                )
                items_out.append(
                    {
                        "title": title,
                        "date": date_str,
                        "summary": summary,
                        "source": source,
                        "image_url": img_url,
                    }
                )
                if len(items_out) >= _MAX_NEWS_PER_SECTION:
                    break
            raw_section = news_data.get(key) or []
            if (
                self._user_language == "ru"
                and items_out
                and not any(_item_has_cyrillic(it) for it in items_out)
                and any(_item_has_cyrillic(it) for it in raw_section)
            ):
                logger.warning(
                    "Briefing section '%s' remained non-Russian; falling back to RSS items",
                    key,
                )
                items_out = []
            if not items_out and raw_section:
                logger.warning(
                    "LLM omitted section '%s' in briefing, falling back to RSS items",
                    key,
                )
                for it in raw_section[:_MAX_NEWS_PER_SECTION]:
                    fallback_title = str(it.get("title") or "").strip()
                    if not fallback_title:
                        continue
                    items_out.append(
                        {
                            "title": fallback_title,
                            "date": self._format_local_pub(
                                str(it.get("published_at") or "")
                            ),
                            "summary": str(it.get("content") or "").strip(),
                            "source": str(it.get("source") or "Источник").strip(),
                            "image_url": str(it.get("image_url") or "").strip(),
                        }
                    )
            normalized[key] = items_out

        return normalized

    def _render_summary_html(
        self,
        *,
        now: datetime,
        weather_line: str,
        reminders: list[Any],
        tasks: list[Any],
    ) -> str:
        icon, edition_title = briefing_edition_label(now)
        sections = [f"{icon} <b>{edition_title} ({now.strftime('%d.%m.%Y')})</b>"]
        if weather_line:
            sections.append(weather_line)

        if reminders:
            rem_lines = ["<b>⏰ Напоминания на сегодня:</b>"]
            for rem in reminders:
                local_dt = rem.run_at.astimezone(self._tz)
                rem_lines.append(
                    f"• {local_dt.strftime('%H:%M')} — {html.escape(rem.text)}"
                )
            sections.append("\n".join(rem_lines))
        else:
            sections.append("⏰ Напоминаний на сегодня нет.")

        if tasks:
            task_lines = ["<b>📌 Актуальные задачи:</b>"]
            for task in tasks:
                proj = f"[{html.escape(task.project)}] " if task.project else ""
                deadline = ""
                task_dl = getattr(task, "deadline", None)
                if task_dl is not None:
                    deadline = f" <i>(до {task_dl.astimezone(self._tz).strftime('%d.%m %H:%M')})</i>"
                task_lines.append(
                    f"• <code>#{task.id}</code> {proj}{html.escape(task.title)}{deadline}"
                )
            sections.append("\n".join(task_lines))
        else:
            sections.append("📌 Открытых задач нет.")

        return "\n\n".join(sections)

    def _render_news_html(
        self,
        *,
        city_name: str,
        news_sections: dict[str, list[dict[str, Any]]],
    ) -> str:
        if not any(news_sections.get(k) for k in ("world", "russia", "city")):
            return ""

        meta_sections = (
            ("world", "🌍 В мире"),
            ("russia", "🇷🇺 В России"),
            ("city", f"📍 {city_name}"),
        )
        news_blocks: list[str] = []
        for key, heading in meta_sections:
            items = news_sections.get(key) or []
            parts = [f"<b>{html.escape(heading)}</b>"]
            if not items:
                parts.append("Заметных свежих новостей за сутки не нашлось.")
            else:
                for idx, it in enumerate(items, start=1):
                    title = html.escape(str(it.get("title") or ""))
                    date_s = str(it.get("date") or "").strip()
                    source = html.escape(str(it.get("source") or ""))
                    summary = html.escape(str(it.get("summary") or ""))
                    date_tag = f" <i>[{html.escape(date_s)}]</i>" if date_s else ""
                    src_tag = f" — {source}" if source else ""
                    line = f"<b>{idx}. {title}</b>{date_tag}{src_tag}"
                    if summary:
                        line = f"{line}\n{summary}"
                    parts.append(line)
            news_blocks.append("\n\n".join(parts))

        return "━━━━━━━━━━━━━━━\n📰 <b>Свежие новости</b>\n\n" + "\n\n".join(
            news_blocks
        )

    async def prepare_shared_context(
        self,
        now: datetime | None = None,
    ) -> SharedBriefingContext:
        ref_now = now or self.current_local_time()
        weather_line = ""
        weather_overview: OverviewWeatherData | None = None
        city_name = self._default_city

        if self._weather is not None:
            try:
                if isinstance(self._weather, WeatherIntegration):
                    raw_weather = await self._weather.get_weather(days=2)
                    if raw_weather.get("status") == "ok":
                        weather_line = self._weather.format_brief_from_data(raw_weather)
                        weather_overview = _weather_data_to_overview(raw_weather)
                        city_name = (
                            str(raw_weather.get("city") or self._default_city).strip(
                                " \t\r\n'’\""
                            )
                            or self._default_city
                        )
                else:
                    (
                        weather_line,
                        resolved,
                    ) = await self._weather.get_brief_today_with_city()
                    city_name = resolved.strip(" \t\r\n'’\"") or self._default_city
                    if weather_line:
                        plain_weather = re.sub(r"<[^>]+>", "", weather_line).strip()
                        weather_overview = OverviewWeatherData(
                            city=city_name,
                            temp_c="",
                            feels_like_c="",
                            condition=plain_weather,
                            wind_ms="",
                        )
            except Exception:
                logger.warning("Failed to fetch weather for briefing", exc_info=True)

        news_sections: dict[str, list[dict[str, Any]]] = {}
        images: dict[str, bytes] = {}
        if self._web is not None:
            try:
                news_data = await self._web.fetch_news_digest(city_name, enrich=True)
                news_sections = await self._curate_news_sections(
                    ref_now, city_name, news_data
                )
                image_urls = [
                    str(item.get("image_url") or "")
                    for key in ("world", "russia", "city")
                    for item in (news_sections.get(key) or [])
                    if item.get("image_url")
                ]
                if image_urls:
                    images = await self._web.download_images(image_urls)
            except Exception:
                logger.warning("Failed to fetch/curate news digest", exc_info=True)

        return SharedBriefingContext(
            weather_line=weather_line,
            weather_overview=weather_overview,
            city_name=city_name,
            news_sections=news_sections,
            images=images,
        )

    def _to_news_cards(
        self,
        items: list[dict[str, Any]],
        images: dict[str, bytes],
    ) -> list[NewsCardItem]:
        cards: list[NewsCardItem] = []
        # Lead card gets full photo + up to 5 secondary cards get thumbnails across pages
        photos_used = 0
        for idx, it in enumerate(items[:_MAX_NEWS_PER_SECTION]):
            img_url = str(it.get("image_url") or "")
            raw_img = images.get(img_url) if img_url else None
            if raw_img is not None and (idx == 0 or photos_used < 6):
                photos_used += 1
            else:
                raw_img = None
            cards.append(
                NewsCardItem(
                    title=str(it.get("title") or ""),
                    date=str(it.get("date") or ""),
                    summary=str(it.get("summary") or ""),
                    source=str(it.get("source") or ""),
                    image_bytes=raw_img,
                )
            )
        return cards

    async def build_briefing_package_for_user(
        self,
        user_id: int,
        *,
        now: datetime | None = None,
        shared_context: SharedBriefingContext | None = None,
    ) -> BriefingPackage:
        ref_now = now or self.current_local_time()
        day_start = datetime.combine(ref_now.date(), time.min, tzinfo=self._tz)
        day_end = datetime.combine(ref_now.date(), time.max, tzinfo=self._tz)

        if shared_context is not None:
            ctx = shared_context
            reminders, tasks = await asyncio.gather(
                self._reminder_service.get_reminders_between(
                    user_id, day_start, day_end
                ),
                self._task_service.list_tasks(user_id, status="pending", limit=10),
            )
        else:
            ctx, reminders, tasks = await asyncio.gather(
                self.prepare_shared_context(ref_now),
                self._reminder_service.get_reminders_between(
                    user_id, day_start, day_end
                ),
                self._task_service.list_tasks(user_id, status="pending", limit=10),
            )

        city_name = ctx.city_name or self._default_city
        summary_html = self._render_summary_html(
            now=ref_now,
            weather_line=ctx.weather_line,
            reminders=reminders,
            tasks=tasks,
        )
        news_html = self._render_news_html(
            city_name=city_name,
            news_sections=ctx.news_sections,
        )
        html_fallback = f"{summary_html}\n\n{news_html}" if news_html else summary_html

        has_news = any(ctx.news_sections.get(k) for k in ("world", "russia", "city"))
        overview_page: tuple[str, bytes] | None = None
        pages: list[tuple[str, bytes]] = []

        if ctx.weather_overview is not None or has_news:
            rem_texts = [
                f"{rem.run_at.astimezone(self._tz).strftime('%H:%M')} — {rem.text}"
                for rem in reminders
            ]
            task_texts: list[str] = []
            for t in tasks:
                proj = f"[{t.project}] " if t.project else ""
                dl = ""
                task_dl = getattr(t, "deadline", None)
                if task_dl is not None:
                    dl = f" (до {task_dl.astimezone(self._tz).strftime('%d.%m %H:%M')})"
                task_texts.append(f"#{t.id} {proj}{t.title}{dl}")

            overview_data = OverviewCardData(
                now=ref_now,
                city_name=city_name,
                weather=ctx.weather_overview,
                reminders=rem_texts,
                tasks=task_texts,
            )
            try:
                overview_page = await self._renderer.render_overview(overview_data)
            except Exception:
                logger.exception(
                    "Morning overview card rendering failed, falling back to HTML text"
                )
                overview_page = None

        if has_news:
            issue = NewspaperIssueData(
                now=ref_now,
                city_name=city_name,
                world=self._to_news_cards(
                    ctx.news_sections.get("world") or [], ctx.images
                ),
                russia=self._to_news_cards(
                    ctx.news_sections.get("russia") or [], ctx.images
                ),
                city=self._to_news_cards(
                    ctx.news_sections.get("city") or [], ctx.images
                ),
            )
            try:
                pages = await self._renderer.render_issue(issue)
            except Exception:
                logger.exception(
                    "Newspaper rendering failed, falling back to HTML text"
                )
                pages = []

        return BriefingPackage(
            summary_html=summary_html,
            overview_page=overview_page,
            pages=pages,
            news_html=news_html,
            html_fallback=html_fallback,
        )

    async def build_digest_for_user(
        self,
        user_id: int,
        *,
        now: datetime | None = None,
        shared_context: SharedBriefingContext | None = None,
    ) -> str:
        pkg = await self.build_briefing_package_for_user(
            user_id,
            now=now,
            shared_context=shared_context,
        )
        return pkg.html_fallback
