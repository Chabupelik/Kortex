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

from app.integrations.weather import WeatherIntegration
from app.integrations.web import (
    WebIntegration,
    _normalize_title_key,
    _parse_published_at,
)
from app.services.assistant_service import LLMClientProtocol
from app.services.newspaper_renderer import (
    NewsCardItem,
    NewspaperIssueData,
    NewspaperRenderer,
    WeatherSummaryData,
)
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SharedBriefingContext:
    weather_line: str = ""
    weather_data: WeatherSummaryData | None = None
    city_name: str = ""
    news_sections: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    images: dict[str, bytes] = field(default_factory=dict)


@dataclass(slots=True)
class BriefingPackage:
    pages: list[tuple[str, bytes]]
    html_fallback: str
    caption: str | None = None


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


def _weather_to_summary(data: dict[str, Any]) -> WeatherSummaryData | None:
    if data.get("status") != "ok":
        return None
    cur = data.get("current") or {}
    daily = data.get("daily") or []
    day_range = ""
    precip = ""
    if daily:
        today = daily[0]
        t_min = today.get("temp_min_c")
        t_max = today.get("temp_max_c")
        if t_min is not None and t_max is not None:
            day_range = f"{t_min}…{t_max}"
        if today.get("precip_prob_pct") is not None:
            precip = str(today["precip_prob_pct"])

    return WeatherSummaryData(
        city=str(data.get("city") or ""),
        temp_c=str(cur.get("temp_c", "")),
        feels_like_c=str(cur.get("feels_like_c", "")),
        condition=str(cur.get("condition") or ""),
        wind_ms=str(cur.get("wind_ms", "")),
        day_range_c=day_range,
        precip_pct=precip,
    )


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
    ) -> None:
        self._reminder_service = reminder_service
        self._task_service = task_service
        self._weather = weather_integration
        self._web = web_integration
        self._llm = llm_client
        self._tz = self._resolve_timezone(timezone_name)
        self._default_city = default_city
        self._renderer = renderer or NewspaperRenderer()

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return UTC

    def current_local_time(self) -> datetime:
        return datetime.now(self._tz)

    def _format_local_date(self, raw_pub: str) -> str:
        dt = _parse_published_at(raw_pub)
        if dt is None:
            return ""
        return dt.astimezone(self._tz).strftime("%d.%m")

    def _format_local_pub(self, raw_pub: str) -> str:
        dt = _parse_published_at(raw_pub)
        if dt is None:
            return ""
        return dt.astimezone(self._tz).strftime("%d.%m %H:%M")

    def _render_llm_news_input(
        self,
        city_name: str,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> str:
        sections = (
            ("world", f"В мире ({city_name} не путать)"),
            ("russia", "В России"),
            ("city", city_name),
        )
        blocks: list[str] = []
        for key, heading in sections:
            items = news_data.get(key) or []
            lines = [f"### {key}: {heading}"]
            if not items:
                lines.append("(нет свежих материалов)")
            else:
                for idx, item in enumerate(items[:10], start=1):
                    src = str(item.get("source") or "Источник").strip()
                    when = self._format_local_pub(str(item.get("published_at") or ""))
                    meta = f"{src}, {when}" if when else src
                    title = str(item.get("title") or "").strip()
                    summary = str(item.get("content") or "").strip()
                    url = str(item.get("url") or "").strip()
                    detail = f" — {summary}" if summary else " (только заголовок)"
                    lines.append(f"{idx}. [{meta}] {title}{detail} | {url}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _build_metadata_lookup(
        self,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
        by_url: dict[str, tuple[str, str]] = {}
        by_title: dict[str, tuple[str, str]] = {}
        for key in ("world", "russia", "city"):
            for item in news_data.get(key) or []:
                url = str(item.get("url") or "").strip()
                date_str = self._format_local_date(str(item.get("published_at") or ""))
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

        if self._llm is not None:
            raw_feed_text = self._render_llm_news_input(city_name, news_data)
            system_prompt = (
                f"Ты редактор современной цифровой газеты Kortex Daily на {now.strftime('%d.%m.%Y')}.\n"
                "Верни ТОЛЬКО валидный JSON вида:\n"
                "{\n"
                '  "world": [{"title": "...", "date": "07.12", "summary": "...", "source": "BBC", "url": "https://..."}],\n'
                '  "russia": [...],\n'
                '  "city": [...]\n'
                "}\n\n"
                "Правила:\n"
                "- В каждом из 3 разделов (world, russia, city) отбери 3–4 самые важные, "
                "содержательные и свежие новости строго по фактам из входных материалов.\n"
                "- НЕ бери жёлтую прессу, рекламу, гороскопы/праздники и дубли.\n"
                "- КРИТИЧНО: пользователь НЕ будет открывать ссылки — твоя выжимка должна "
                "полностью раскрывать суть! Если в материале сказано, что кто-то ответил, "
                "принял закон или ввёл график — ОБЯЗАТЕЛЬНО напиши, ЧТО ИМЕННО он ответил, "
                "какие меры приняты или какие цифры/даты названы.\n"
                "- НИКАКОЙ воды и клифхэнгеров вроде «прокомментировал недовольство» или "
                "«рассказали подробности»! Если у заметки только пустой заголовок без фактов "
                "— выбери другую новость с полным текстом.\n"
                f"- В раздел city ({city_name}) приоритетно ставь новости именно этого города "
                "и края (бытовые события, ЖКХ/транспорт/погода/анонсы), избегай новостей "
                "соседних республик.\n"
                "- Поле date: строго ДД.ММ исходной заметки. title: чёткий заголовок (4–8 слов). "
                "summary: 2–3 конкретных предложения (~150–260 символов), БЕЗ ссылок и emoji. "
                "source и url — точно из входного списка."
            )
            try:
                completion = await self._llm.chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": raw_feed_text},
                    ],
                    tools=None,
                    temperature=0.3,
                    response_format={"type": "json_object"},
                )
                parsed = _parse_digest_json(completion.content or "")
                if parsed and any(parsed.values()):
                    curated = parsed
            except Exception:
                logger.warning(
                    "LLM news curation failed, falling back to RSS items",
                    exc_info=True,
                )

        if curated is None:
            curated = {
                key: [
                    {
                        "title": str(it.get("title") or "").strip(),
                        "date": self._format_local_date(
                            str(it.get("published_at") or "")
                        ),
                        "summary": str(it.get("content") or "").strip(),
                        "source": str(it.get("source") or "Источник").strip(),
                        "url": str(it.get("url") or "").strip(),
                        "image_url": str(it.get("image_url") or "").strip(),
                    }
                    for it in (news_data.get(key) or [])[:4]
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
                        "summary": str(raw.get("summary") or "").strip(),
                        "source": str(raw.get("source") or "Источник").strip(),
                        "image_url": img_url,
                    }
                )
                if len(items_out) >= 4:
                    break
            normalized[key] = items_out

        return normalized

    def _render_html_fallback(
        self,
        *,
        now: datetime,
        city_name: str,
        weather_line: str,
        reminders: list[Any],
        tasks: list[Any],
        news_sections: dict[str, list[dict[str, Any]]],
    ) -> str:
        sections = [f"☀️ <b>Утренний брифинг ({now.strftime('%d.%m.%Y')})</b>"]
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
                task_lines.append(f"• {proj}{html.escape(task.title)}")
            sections.append("\n".join(task_lines))
        else:
            sections.append("📌 Открытых задач нет.")

        if any(news_sections.get(k) for k in ("world", "russia", "city")):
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

            sections.append(
                "━━━━━━━━━━━━━━━\n📰 <b>Свежие новости</b>\n\n"
                + "\n\n".join(news_blocks)
            )

        return "\n\n".join(sections)

    async def prepare_shared_context(
        self,
        now: datetime | None = None,
    ) -> SharedBriefingContext:
        ref_now = now or self.current_local_time()
        weather_line = ""
        weather_data: WeatherSummaryData | None = None
        city_name = self._default_city

        if self._weather is not None:
            if isinstance(self._weather, WeatherIntegration):
                try:
                    raw_weather = await self._weather.get_weather(days=1)
                    if raw_weather.get("status") == "ok":
                        weather_line = self._weather.format_brief_from_data(raw_weather)
                        weather_data = _weather_to_summary(raw_weather)
                        city_name = (
                            str(raw_weather.get("city") or self._default_city).strip(
                                " \t\r\n'’\""
                            )
                            or self._default_city
                        )
                except Exception:
                    logger.warning(
                        "Failed to fetch weather for briefing", exc_info=True
                    )
            else:
                weather_line, resolved = await self._weather.get_brief_today_with_city()
                city_name = resolved.strip(" \t\r\n'’\"") or self._default_city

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
            weather_data=weather_data,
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
        # Lead card gets full photo + up to 2 secondary cards get thumbnails
        photos_used = 0
        for idx, it in enumerate(items[:4]):
            img_url = str(it.get("image_url") or "")
            raw_img = images.get(img_url) if img_url else None
            if raw_img is not None and (idx == 0 or photos_used < 3):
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
        html_fallback = self._render_html_fallback(
            now=ref_now,
            city_name=city_name,
            weather_line=ctx.weather_line,
            reminders=reminders,
            tasks=tasks,
            news_sections=ctx.news_sections,
        )

        has_news = any(ctx.news_sections.get(k) for k in ("world", "russia", "city"))
        pages: list[tuple[str, bytes]] = []
        caption: str | None = None

        if has_news:
            rem_texts = [
                f"{rem.run_at.astimezone(self._tz).strftime('%H:%M')} — {rem.text}"
                for rem in reminders
            ]
            task_texts = [
                f"[{t.project}] {t.title}" if t.project else t.title for t in tasks
            ]
            issue = NewspaperIssueData(
                now=ref_now,
                city_name=city_name,
                weather=ctx.weather_data,
                reminders=rem_texts,
                tasks=task_texts,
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

            total_plans = len(rem_texts) + len(task_texts)
            if pages and total_plans > 3:
                cap_parts: list[str] = []
                if rem_texts:
                    cap_parts.append(
                        "<b>⏰ Напоминания на сегодня:</b>\n"
                        + "\n".join(f"• {html.escape(r)}" for r in rem_texts)
                    )
                if task_texts:
                    cap_parts.append(
                        "<b>📌 Актуальные задачи:</b>\n"
                        + "\n".join(f"• {html.escape(t)}" for t in task_texts)
                    )
                caption = "\n\n".join(cap_parts)[:1024]

        return BriefingPackage(
            pages=pages,
            html_fallback=html_fallback,
            caption=caption,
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
