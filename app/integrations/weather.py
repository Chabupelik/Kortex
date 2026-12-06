from __future__ import annotations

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
                        "temperature_2m,apparent_temperature,precipitation,"
                        "weather_code,wind_speed_10m"
                    ),
                    "hourly": (
                        "temperature_2m,precipitation_probability,"
                        "weather_code,wind_speed_10m"
                    ),
                    "daily": (
                        "weather_code,temperature_2m_max,temperature_2m_min,"
                        "precipitation_probability_max"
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
        d_codes = daily.get("weather_code", [])

        forecast = []
        for idx, day_str in enumerate(dates):
            forecast.append(
                {
                    "date": day_str,
                    "temp_min_c": t_min[idx] if idx < len(t_min) else None,
                    "temp_max_c": t_max[idx] if idx < len(t_max) else None,
                    "precip_prob_pct": precip_prob[idx]
                    if idx < len(precip_prob)
                    else None,
                    "condition": _describe_wmo(
                        d_codes[idx] if idx < len(d_codes) else None
                    ),
                }
            )

        hourly = data.get("hourly", {})
        h_times = hourly.get("time", [])
        h_temps = hourly.get("temperature_2m", [])
        h_precip = hourly.get("precipitation_probability", [])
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
            hourly_forecast.append(
                {
                    "time": str(h_times[idx])[11:16],
                    "temp_c": h_temps[idx] if idx < len(h_temps) else None,
                    "precip_prob_pct": h_precip[idx] if idx < len(h_precip) else None,
                    "wind_ms": h_wind[idx] if idx < len(h_wind) else None,
                    "condition": _describe_wmo(
                        h_codes[idx] if idx < len(h_codes) else None
                    ),
                }
            )

        raw_loc_name = str(loc.get("name") or target_city).strip(" \t\r\n'’\"")
        if _CYRILLIC_RE.search(target_city) and not _CYRILLIC_RE.search(raw_loc_name):
            display_city = target_city
        else:
            display_city = raw_loc_name or target_city
        return {
            "status": "ok",
            "city": display_city,
            "country": loc.get("country", ""),
            "current": {
                "temp_c": current.get("temperature_2m"),
                "feels_like_c": current.get("apparent_temperature"),
                "wind_ms": current.get("wind_speed_10m"),
                "precipitation_mm": current.get("precipitation"),
                "condition": _describe_wmo(current.get("weather_code")),
            },
            "hourly_next_24h": hourly_forecast,
            "daily": forecast,
        }

    def format_brief_from_data(self, data: dict[str, Any]) -> str:
        if data.get("status") != "ok":
            return ""

        cur = data["current"]
        daily = data.get("daily") or []
        day_part = ""
        if daily:
            today = daily[0]
            day_part = (
                f", днём {today['temp_min_c']}…{today['temp_max_c']}°C"
                f" (вероятность осадков {today['precip_prob_pct']}%)"
            )

        return (
            f"🌤 <b>Погода ({data['city']}):</b> {cur['temp_c']}°C "
            f"(ощущается {cur['feels_like_c']}°C), {cur['condition']}, "
            f"ветер {cur['wind_ms']} м/с{day_part}"
        )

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
