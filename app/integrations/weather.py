from __future__ import annotations

import html
import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")


_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_WMO_CODES_RU: dict[int, str] = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "изморозь",
    51: "слабая морось",
    53: "морось",
    55: "сильная морось",
    61: "небольшой дождь",
    63: "дождь",
    65: "сильный дождь",
    66: "ледяной дождь",
    67: "сильный ледяной дождь",
    71: "небольшой снег",
    73: "снег",
    75: "сильный снег",
    77: "снежная крупа",
    80: "ливень",
    81: "сильный ливень",
    82: "очень сильный ливень",
    85: "снегопад",
    86: "сильный снегопад",
    95: "гроза",
    96: "гроза с градом",
    99: "сильная гроза с градом",
}


def _describe_wmo(code: Any) -> str:
    if isinstance(code, int):
        return _WMO_CODES_RU.get(code, f"код {code}")
    return "неизвестно"


def _fmt_num(val: Any) -> str:
    if isinstance(val, int | float):
        rounded = round(float(val), 1)
        if rounded == -0.0:
            rounded = 0.0
        return f"{rounded:g}"
    return ""


def _is_precip_wmo(code: Any) -> bool:
    return isinstance(code, int) and 51 <= code <= 99


_RAIN_WMO_CODES = frozenset({51, 53, 55, 61, 63, 65, 80, 81, 82, 95, 96, 99})
_FREEZING_WMO_CODES = frozenset({66, 67})
_SNOW_WMO_CODES = frozenset({71, 73, 75, 77, 85, 86})

_OUTFIT_TIERS: tuple[tuple[float, str, str, str], ...] = (
    (
        -22.0,
        "СИЛЬНЫЙ МОРОЗ",
        "Длинный тёплый пуховик с капюшоном, термобельё (верх и низ), плотный свитер или флис и утеплённые брюки.",
        "Тёплая зимняя обувь на толстой подошве, шапка, шарф и варежки.",
    ),
    (
        -11.0,
        "МОРОЗНО",
        "Зимний пуховик или парка, свитер/флис поверх базового слоя и плотные брюки или джинсы (для долгой прогулки — с термобельём).",
        "Шапка, шарф или снуд, перчатки и тёплая зимняя обувь.",
    ),
    (
        -3.0,
        "ЗИМА",
        "Тёплая зимняя куртка, худи или джемпер и плотные джинсы/брюки.",
        "Шапка, перчатки и закрытая обувь на рельефной подошве.",
    ),
    (
        4.0,
        "ПРОХЛАДНО",
        "Демисезонная куртка или утеплённое пальто, толстовка/джемпер и обычные брюки или джинсы.",
        "Ботинки или плотные кроссовки; на ветру пригодится лёгкая шапка.",
    ),
    (
        11.0,
        "СВЕЖО",
        "Ветровка, бомбер или лёгкое пальто поверх худи/лонгслива и джинсы или брюки.",
        "Закрытые кроссовки или ботинки.",
    ),
    (
        17.0,
        "УМЕРЕННО",
        "Лёгкая куртка, кардиган или плотная кофта поверх футболки и джинсы/чиносы.",
        "Обычные кроссовки или кеды.",
    ),
    (
        23.0,
        "ТЕПЛО",
        "Футболка или рубашка (на вечер захвати лёгкую кофту) и лёгкие брюки или джинсы.",
        "Кроссовки, кеды или лёгкая обувь.",
    ),
    (
        float("inf"),
        "ЖАРКО",
        "Лёгкая дышащая одежда из хлопка или льна, шорты или свободные брюки.",
        "Лёгкая открытая обувь, солнечные очки и головной убор.",
    ),
)


def build_precip_outlook(
    cur: dict[str, Any],
    today: dict[str, Any] | None,
    hourly: list[dict[str, Any]],
) -> tuple[str, bool]:
    window = hourly[:6]
    precip_slots = [
        slot
        for slot in window
        if _is_precip_wmo(slot.get("weather_code"))
        or (slot.get("precipitation_mm") or 0) > 0
        or (slot.get("precip_prob_pct") or 0) >= 40
    ]

    kinds: list[str] = []
    if _is_precip_wmo(cur.get("weather_code")) and cur.get("condition"):
        kinds.append(str(cur["condition"]))
    for slot in precip_slots:
        cond = str(slot.get("condition") or "").strip()
        if cond and _is_precip_wmo(slot.get("weather_code")) and cond not in kinds:
            kinds.append(cond)
    if (
        not kinds
        and today is not None
        and _is_precip_wmo(today.get("weather_code"))
        and today.get("condition")
    ):
        kinds.append(str(today["condition"]))

    probs = [
        p
        for p in (
            today.get("precip_prob_pct") if today else None,
            *(slot.get("precip_prob_pct") for slot in precip_slots),
        )
        if isinstance(p, int | float)
    ]
    max_prob = int(max(probs)) if probs else None
    sum_mm = today.get("precipitation_sum_mm") if today else None
    mm_val = float(sum_mm) if isinstance(sum_mm, int | float) and sum_mm > 0 else None

    if not precip_slots and not kinds and (max_prob is None or max_prob < 25):
        if max_prob is not None and max_prob > 0:
            return f"без существенных осадков (вероятность до {max_prob}%)", False
        return "без осадков", False

    details: list[str] = []
    times = [str(slot.get("time") or "") for slot in precip_slots if slot.get("time")]
    if len(times) == 1:
        details.append(f"около {times[0]}")
    elif len(times) > 1:
        details.append(f"с {times[0]} до {times[-1]}")
    if max_prob is not None:
        details.append(f"вероятность до {max_prob}%")
    if mm_val is not None:
        details.append(f"~{_fmt_num(mm_val)} мм")

    kind_text = ", ".join(kinds) if kinds else "возможны осадки"
    if details:
        return f"{kind_text} ({', '.join(details)})", True
    return kind_text, True


def build_outfit_advice(data: dict[str, Any]) -> tuple[str, str]:
    cur = data.get("current") or {}
    daily = data.get("daily") or []
    today = daily[0] if daily else None
    hourly = data.get("hourly_next_24h") or []

    feels_vals = [
        float(v)
        for v in (cur.get("feels_like_c"), cur.get("temp_c"))
        if isinstance(v, int | float)
    ]
    effective_temp = min(feels_vals) if feels_vals else 10.0

    tag, base_text, accessories_text = _OUTFIT_TIERS[-1][1:]
    for max_t, tier_tag, tier_base, tier_acc in _OUTFIT_TIERS:
        if effective_temp <= max_t:
            tag, base_text, accessories_text = tier_tag, tier_base, tier_acc
            break

    codes: set[int] = set()
    cur_code = cur.get("weather_code")
    if isinstance(cur_code, int):
        codes.add(cur_code)
    if today is not None and isinstance(today.get("weather_code"), int):
        codes.add(int(today["weather_code"]))
    for slot in hourly[:6]:
        s_code = slot.get("weather_code")
        if isinstance(s_code, int):
            codes.add(s_code)

    wind_candidates = [
        float(v)
        for v in (
            cur.get("wind_gusts_ms"),
            cur.get("wind_ms"),
            today.get("wind_max_ms") if today else None,
            *(slot.get("wind_ms") for slot in hourly[:6]),
        )
        if isinstance(v, int | float)
    ]
    high_gusts = bool(wind_candidates and max(wind_candidates) >= 8.5)

    has_freezing = bool(codes & _FREEZING_WMO_CODES)
    has_snow = bool(codes & _SNOW_WMO_CODES)
    has_rain = bool(codes & _RAIN_WMO_CODES)

    swing = False
    if today is not None:
        t_min = today.get("temp_min_c")
        t_max = today.get("temp_max_c")
        if isinstance(t_min, int | float) and isinstance(t_max, int | float):
            swing = (float(t_max) - float(t_min)) >= 9.0

    notes: list[str] = []
    if has_freezing:
        tag = f"{tag} · ГОЛОЛЁД"
        notes.append(
            "Возможен ледяной дождь и скользкие тротуары — нужен непромокаемый верх и цепкая подошва."
        )
    elif has_rain:
        tag = f"{tag} · ДОЖДЬ"
        if high_gusts:
            notes.append(
                "Ожидается дождь с порывистым ветром — лучше непромокаемая куртка с капюшоном, зонт будет сдувать."
            )
        else:
            notes.append("Захвати зонт и водоотталкивающую верхнюю одежду.")
    elif has_snow and effective_temp <= 2.0:
        tag = f"{tag} · СНЕГ"
        snow_wind = " и порывов ветра" if high_gusts else ""
        notes.append(
            f"Из-за снега{snow_wind} выбирай верх с капюшоном и обувь на нескользящей подошве."
        )
    elif high_gusts:
        tag = f"{tag} · ВЕТЕР"
        notes.append("Порывистый ветер — пригодится высокий воротник или капюшон.")

    if swing:
        notes.append(
            "За день заметный перепад температур — одевайся слоями, чтобы днём было не жарко."
        )

    parts = [base_text, accessories_text, *notes]
    return tag, " ".join(parts)


class WeatherIntegration:
    def __init__(
        self,
        default_city: str = "Moscow",
        timezone_name: str = "Europe/Moscow",
    ) -> None:
        self._default_city = default_city
        self._timezone_name = timezone_name

    async def get_weather(
        self,
        city: str | None = None,
        days: int = 3,
    ) -> dict[str, Any]:
        target_city = (city or self._default_city).strip() or self._default_city
        forecast_days = max(1, min(days, 7))

        async with httpx.AsyncClient(timeout=12.0) as client:
            geo_resp = await client.get(
                _GEOCODING_URL,
                params={
                    "name": target_city,
                    "count": 1,
                    "language": "ru",
                    "format": "json",
                },
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()

            locations = geo_data.get("results") or []
            if not locations:
                return {"status": "not_found", "city": target_city}

            loc = locations[0]
            weather_resp = await client.get(
                _FORECAST_URL,
                params={
                    "latitude": loc["latitude"],
                    "longitude": loc["longitude"],
                    "current": (
                        "temperature_2m,apparent_temperature,relative_humidity_2m,"
                        "precipitation,weather_code,wind_speed_10m,wind_gusts_10m"
                    ),
                    "hourly": (
                        "temperature_2m,precipitation_probability,precipitation,"
                        "weather_code,wind_speed_10m"
                    ),
                    "daily": (
                        "weather_code,temperature_2m_max,temperature_2m_min,"
                        "precipitation_sum,precipitation_probability_max,"
                        "wind_speed_10m_max"
                    ),
                    "wind_speed_unit": "ms",
                    "timezone": self._timezone_name,
                    "forecast_days": forecast_days,
                },
            )
            weather_resp.raise_for_status()
            data = weather_resp.json()

        current = data.get("current", {})
        daily = data.get("daily", {})
        dates = daily.get("time", [])
        t_max = daily.get("temperature_2m_max", [])
        t_min = daily.get("temperature_2m_min", [])
        precip_prob = daily.get("precipitation_probability_max", [])
        precip_sum = daily.get("precipitation_sum", [])
        d_wind_max = daily.get("wind_speed_10m_max", [])
        d_codes = daily.get("weather_code", [])

        forecast = []
        for idx, day_str in enumerate(dates):
            d_code = d_codes[idx] if idx < len(d_codes) else None
            forecast.append(
                {
                    "date": day_str,
                    "temp_min_c": t_min[idx] if idx < len(t_min) else None,
                    "temp_max_c": t_max[idx] if idx < len(t_max) else None,
                    "precip_prob_pct": precip_prob[idx]
                    if idx < len(precip_prob)
                    else None,
                    "precipitation_sum_mm": precip_sum[idx]
                    if idx < len(precip_sum)
                    else None,
                    "wind_max_ms": d_wind_max[idx] if idx < len(d_wind_max) else None,
                    "weather_code": d_code if isinstance(d_code, int) else None,
                    "condition": _describe_wmo(d_code),
                }
            )

        hourly = data.get("hourly", {})
        h_times = hourly.get("time", [])
        h_temps = hourly.get("temperature_2m", [])
        h_precip = hourly.get("precipitation_probability", [])
        h_precip_mm = hourly.get("precipitation", [])
        h_codes = hourly.get("weather_code", [])
        h_wind = hourly.get("wind_speed_10m", [])
        current_time = str(current.get("time", ""))

        hourly_forecast = []
        start_idx = 0
        if current_time and h_times:
            for i, ts in enumerate(h_times):
                if str(ts) >= current_time:
                    start_idx = i
                    break

        for idx in range(start_idx, min(len(h_times), start_idx + 24), 3):
            h_code = h_codes[idx] if idx < len(h_codes) else None
            hourly_forecast.append(
                {
                    "time": str(h_times[idx])[11:16],
                    "temp_c": h_temps[idx] if idx < len(h_temps) else None,
                    "precip_prob_pct": h_precip[idx] if idx < len(h_precip) else None,
                    "precipitation_mm": h_precip_mm[idx]
                    if idx < len(h_precip_mm)
                    else None,
                    "wind_ms": h_wind[idx] if idx < len(h_wind) else None,
                    "weather_code": h_code if isinstance(h_code, int) else None,
                    "condition": _describe_wmo(h_code),
                }
            )

        raw_loc_name = str(loc.get("name") or target_city).strip(" \t\r\n'’\"")
        if _CYRILLIC_RE.search(target_city) and not _CYRILLIC_RE.search(raw_loc_name):
            display_city = target_city
        else:
            display_city = raw_loc_name or target_city
        cur_code = current.get("weather_code")
        result_data: dict[str, Any] = {
            "status": "ok",
            "city": display_city,
            "country": loc.get("country", ""),
            "current": {
                "temp_c": current.get("temperature_2m"),
                "feels_like_c": current.get("apparent_temperature"),
                "humidity_pct": current.get("relative_humidity_2m"),
                "wind_ms": current.get("wind_speed_10m"),
                "wind_gusts_ms": current.get("wind_gusts_10m"),
                "precipitation_mm": current.get("precipitation"),
                "weather_code": cur_code if isinstance(cur_code, int) else None,
                "condition": _describe_wmo(cur_code),
            },
            "hourly_next_24h": hourly_forecast,
            "daily": forecast,
        }
        outfit_tag, outfit_text = build_outfit_advice(result_data)
        result_data["outfit_advice"] = {"tag": outfit_tag, "text": outfit_text}
        return result_data

    def format_brief_from_data(self, data: dict[str, Any]) -> str:
        if data.get("status") != "ok":
            return ""

        cur = data.get("current") or {}
        daily = data.get("daily") or []
        today = daily[0] if daily else None
        hourly = data.get("hourly_next_24h") or []

        city = html.escape(str(data.get("city") or self._default_city))
        temp_s = _fmt_num(cur.get("temp_c")) or str(cur.get("temp_c"))
        feels_s = _fmt_num(cur.get("feels_like_c")) or str(cur.get("feels_like_c"))
        cond = html.escape(str(cur.get("condition") or ""))
        wind_ms = cur.get("wind_ms")
        gusts_ms = cur.get("wind_gusts_ms")
        humidity = cur.get("humidity_pct")

        wind_text = f"ветер {_fmt_num(wind_ms)} м/с" if wind_ms is not None else ""
        if (
            isinstance(gusts_ms, int | float)
            and isinstance(wind_ms, int | float)
            and gusts_ms >= wind_ms + 2
        ):
            wind_text += f" (порывы до {_fmt_num(gusts_ms)} м/с)"
        extras = [p for p in (cond, wind_text) if p]
        if humidity is not None:
            extras.append(f"влажность {_fmt_num(humidity)}%")

        header = f"🌤 <b>Погода ({city}):</b> <b>{temp_s}°C</b> (ощущается {feels_s}°C)"
        if extras:
            header += " — " + ", ".join(extras)
        lines = [header]

        if today is not None:
            t_min = _fmt_num(today.get("temp_min_c"))
            t_max = _fmt_num(today.get("temp_max_c"))
            day_parts: list[str] = []
            if t_min and t_max:
                day_parts.append(f"{t_min}…{t_max}°C")
            day_cond = str(today.get("condition") or "").strip()
            if day_cond and day_cond != "неизвестно":
                day_parts.append(html.escape(day_cond))
            if day_parts:
                lines.append(f"• <b>Днём:</b> {', '.join(day_parts)}")

        precip_text, _ = build_precip_outlook(cur, today, hourly)
        if precip_text:
            lines.append(f"• <b>Осадки:</b> {html.escape(precip_text)}")

        if hourly:
            slot_strs: list[str] = []
            for slot in hourly[:5]:
                t_str = str(slot.get("time") or "").strip()
                s_temp = _fmt_num(slot.get("temp_c"))
                s_cond = str(slot.get("condition") or "").strip()
                if not t_str or not s_temp:
                    continue
                cond_note = f" ({html.escape(s_cond)})" if s_cond else ""
                slot_strs.append(f"{html.escape(t_str)} {s_temp}°C{cond_note}")
            if slot_strs:
                lines.append("• <b>По часам:</b> " + " · ".join(slot_strs))

        _, outfit_text = build_outfit_advice(data)
        if outfit_text:
            lines.append(f"• <b>Что надеть:</b> {html.escape(outfit_text)}")

        return "\n".join(lines)

    async def get_brief_today_with_city(self) -> tuple[str, str]:
        try:
            data = await self.get_weather(days=1)
        except Exception:
            logger.warning("Failed to fetch weather for morning digest", exc_info=True)
            return "", self._default_city

        if data.get("status") != "ok":
            return "", self._default_city

        return self.format_brief_from_data(data), str(
            data.get("city") or self._default_city
        )

    async def format_brief_today(self) -> str:
        brief, _ = await self.get_brief_today_with_city()
        return brief
