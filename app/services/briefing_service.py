from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from datetime import UTC, datetime, time, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.integrations.weather import WeatherIntegration
from app.integrations.web import WebIntegration, _parse_published_at
from app.services.assistant_service import LLMClientProtocol
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService

logger = logging.getLogger(__name__)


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
    ) -> None:
        self._reminder_service = reminder_service
        self._task_service = task_service
        self._weather = weather_integration
        self._web = web_integration
        self._llm = llm_client
        self._tz = self._resolve_timezone(timezone_name)
        self._default_city = default_city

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
                for idx, item in enumerate(items[:12], start=1):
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

    def _build_url_date_lookup(
        self,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for key in ("world", "russia", "city"):
            for item in news_data.get(key) or []:
                url = str(item.get("url") or "").strip()
                date_str = self._format_local_date(str(item.get("published_at") or ""))
                if url and date_str:
                    lookup[url] = date_str
        return lookup

    def _render_structured_news_html(
        self,
        city_name: str,
        structured: dict[str, list[dict[str, Any]]],
        url_dates: dict[str, str],
    ) -> str:
        sections = (
            ("world", "🌍 В мире"),
            ("russia", "🇷🇺 В России"),
            ("city", f"📍 {city_name}"),
        )
        blocks: list[str] = []
        for key, heading in sections:
            items = structured.get(key) or []
            section_parts = [f"<b>{html.escape(heading)}</b>"]
            if not items:
                section_parts.append("Заметных свежих новостей за сутки не нашлось.")
            else:
                for idx, item in enumerate(items[:4], start=1):
                    title = html.escape(str(item.get("title") or "").strip())
                    if not title:
                        continue
                    url = str(item.get("url") or "").strip()
                    date_str = str(item.get("date") or "").strip() or url_dates.get(
                        url, ""
                    )
                    source = html.escape(str(item.get("source") or "Источник").strip())
                    summary = html.escape(str(item.get("summary") or "").strip())

                    date_tag = f" <i>({html.escape(date_str)})</i>" if date_str else ""
                    safe_url = html.escape(url, quote=True)
                    src_part = (
                        f'(<a href="{safe_url}">{source}</a>)' if url else f"({source})"
                    )
                    if summary:
                        body = f"{summary} {src_part}"
                    else:
                        body = src_part

                    section_parts.append(f"<b>{idx}. {title}</b>{date_tag}\n{body}")
            blocks.append("\n\n".join(section_parts))
        return "\n\n".join(blocks)

    async def _summarize_news(
        self,
        now: datetime,
        city_name: str,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> str:
        if not any(news_data.get(key) for key in ("world", "russia", "city")):
            return ""

        url_dates = self._build_url_date_lookup(news_data)

        if self._llm is not None:
            raw_feed_text = self._render_llm_news_input(city_name, news_data)
            system_prompt = (
                f"Ты редактор утреннего новостного брифинга Kortex на {now.strftime('%d.%m.%Y')}.\n"
                "Верни ТОЛЬКО валидный JSON вида:\n"
                "{\n"
                '  "world": [{"title": "...", "date": "06.12", "summary": "...", "source": "BBC", "url": "https://..."}],\n'
                '  "russia": [...],\n'
                '  "city": [...]\n'
                "}\n\n"
                "Правила:\n"
                "- В каждом из 3 разделов (world, russia, city) отбери 3–4 самые важные, "
                "содержательные и свежие новости строго по фактам из входного списка.\n"
                "- НЕ бери жёлтую прессу, рекламу, гороскопы/праздники и дубли.\n"
                "- КРИТИЧНО: НЕ пиши бессодержательную воду/тавтологию! Если у заметки "
                "только заголовок без конкретики (например, неизвестно, где и что именно "
                "произошло) — НЕ выдумывай общие фразы, а просто выбери вместо неё другую "
                "новость из списка, где в описании есть конкретные факты, место и цифры.\n"
                f"- В раздел city ({city_name}) приоритетно ставь новости именно этого города "
                "и края (анонсы, ЖКХ/транспорт/погода/городские события), избегай новостей соседних республик.\n"
                "- Поле date заполняй строго в формате ДД.ММ из даты исходной заметки.\n"
                "- title: короткий понятный заголовок (4–8 слов). summary: 1–2 конкретных "
                "предложения с деталями (кто, где, что, цифры). source и url — точно из входа."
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
                structured = _parse_digest_json(completion.content or "")
                if structured and any(structured.values()):
                    return self._render_structured_news_html(
                        city_name, structured, url_dates
                    )
            except Exception:
                logger.warning(
                    "LLM news digest summary failed, falling back to RSS bullets",
                    exc_info=True,
                )

        return self._format_news_fallback(city_name, news_data)

    def _format_news_fallback(
        self,
        city_name: str,
        news_data: dict[str, list[dict[str, Any]]],
    ) -> str:
        fallback_structured: dict[str, list[dict[str, Any]]] = {}
        url_dates = self._build_url_date_lookup(news_data)
        for key in ("world", "russia", "city"):
            items = news_data.get(key) or []
            fallback_structured[key] = [
                {
                    "title": str(it.get("title") or "").strip(),
                    "date": self._format_local_date(str(it.get("published_at") or "")),
                    "summary": str(it.get("content") or "").strip(),
                    "source": str(it.get("source") or "Источник").strip(),
                    "url": str(it.get("url") or "").strip(),
                }
                for it in items[:3]
            ]
        return self._render_structured_news_html(
            city_name, fallback_structured, url_dates
        )

    async def prepare_shared_context(
        self,
        now: datetime | None = None,
    ) -> tuple[str, str]:
        ref_now = now or self.current_local_time()
        weather_line = ""
        city_name = self._default_city

        if self._weather is not None:
            (
                weather_line,
                resolved_city,
            ) = await self._weather.get_brief_today_with_city()
            city_name = resolved_city.strip(" \t\r\n'’\"") or self._default_city

        news_block = ""
        if self._web is not None:
            try:
                news_data = await self._web.fetch_news_digest(city_name)
                news_block = await self._summarize_news(ref_now, city_name, news_data)
            except Exception:
                logger.warning("Failed to fetch/format news digest", exc_info=True)

        return weather_line, news_block

    async def build_digest_for_user(
        self,
        user_id: int,
        *,
        now: datetime | None = None,
        shared_context: tuple[str, str] | None = None,
    ) -> str:
        ref_now = now or self.current_local_time()
        day_start = datetime.combine(ref_now.date(), time.min, tzinfo=self._tz)
        day_end = datetime.combine(ref_now.date(), time.max, tzinfo=self._tz)

        if shared_context is not None:
            weather_line, news_block = shared_context
            reminders, tasks = await asyncio.gather(
                self._reminder_service.get_reminders_between(
                    user_id, day_start, day_end
                ),
                self._task_service.list_tasks(user_id, status="pending", limit=10),
            )
        else:
            (weather_line, news_block), reminders, tasks = await asyncio.gather(
                self.prepare_shared_context(ref_now),
                self._reminder_service.get_reminders_between(
                    user_id, day_start, day_end
                ),
                self._task_service.list_tasks(user_id, status="pending", limit=10),
            )

        return self._format_digest(
            ref_now,
            reminders=reminders,
            tasks=tasks,
            weather_line=weather_line,
            news_block=news_block,
        )

    def _format_digest(
        self,
        now: datetime,
        reminders: list[Any],
        tasks: list[Any],
        weather_line: str = "",
        news_block: str = "",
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

        if news_block:
            sections.append(
                f"━━━━━━━━━━━━━━━\n📰 <b>Свежие новости</b>\n\n{news_block}"
            )

        return "\n\n".join(sections)
