from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from app.integrations.weather.formatter import _describe_wmo, build_outfit_advice

_MET_FORECAST_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
_MET_HEADERS = {"User-Agent": "KortexBot/1.0 (+https://github.com/Chabupelik/Kortex)"}

_MET_SYMBOL_TO_WMO: dict[str, int] = {
    "clearsky": 0,
    "fair": 1,
    "partlycloudy": 2,
    "cloudy": 3,
    "fog": 45,
    "lightrain": 61,
    "rain": 63,
    "heavyrain": 65,
    "lightrainshowers": 80,
    "rainshowers": 80,
    "heavyrainshowers": 81,
    "lightsleet": 66,
    "sleet": 66,
    "heavysleet": 67,
    "lightsleetshowers": 66,
    "sleetshowers": 66,
    "heavysleetshowers": 67,
    "lightsnow": 71,
    "snow": 73,
    "heavysnow": 75,
    "lightsnowshowers": 85,
    "snowshowers": 85,
    "heavysnowshowers": 86,
}


def _met_symbol_to_wmo(symbol: Any) -> int | None:
    if not isinstance(symbol, str) or not symbol.strip():
        return None
    base = symbol.strip().lower()
    for suffix in ("_day", "_night", "_polartwilight"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if "thunder" in base:
        return 96 if "hail" in base else 95
    return _MET_SYMBOL_TO_WMO.get(base)


def _apparent_temp_c(
    temp_c: float | None,
    humidity_pct: float | None,
    wind_ms: float | None,
) -> float | None:
    if temp_c is None:
        return None
    rh = 60.0 if humidity_pct is None else float(humidity_pct)
    ws = 0.0 if wind_ms is None else float(wind_ms)
    vapor_pressure = (rh / 100.0) * 6.105 * math.exp(17.27 * temp_c / (237.7 + temp_c))
    return round(temp_c + 0.33 * vapor_pressure - 0.70 * ws - 4.00, 1)


async def fetch_met_norway_fallback(
    client: httpx.AsyncClient,
    *,
    lat: float,
    lon: float,
    display_city: str,
    country: str,
    forecast_days: int,
    timezone_name: str,
    getter: Callable[..., Awaitable[httpx.Response]],
) -> dict[str, Any]:
    resp = await getter(
        client,
        _MET_FORECAST_URL,
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers=_MET_HEADERS,
    )
    payload = resp.json()
    raw_series = (payload.get("properties") or {}).get("timeseries") or []
    if not raw_series:
        raise ValueError("MET Norway returned empty timeseries")

    tz: tzinfo
    try:
        tz = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        tz = UTC

    parsed: list[tuple[datetime, dict[str, Any]]] = []
    for entry in raw_series:
        raw_time = str(entry.get("time") or "").strip()
        if not raw_time:
            continue
        iso = f"{raw_time[:-1]}+00:00" if raw_time.endswith("Z") else raw_time
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        parsed.append((dt.astimezone(tz), entry.get("data") or {}))

    if not parsed:
        raise ValueError("MET Norway returned no valid timestamps")

    t0, cur_data = parsed[0]
    cur_details = (cur_data.get("instant") or {}).get("details") or {}
    cur_next = cur_data.get("next_1_hours") or cur_data.get("next_6_hours") or {}
    cur_sym = (cur_next.get("summary") or {}).get("symbol_code")
    cur_code = _met_symbol_to_wmo(cur_sym)
    cur_precip = (cur_next.get("details") or {}).get("precipitation_amount")
    temp_c = cur_details.get("air_temperature")
    humidity_pct = cur_details.get("relative_humidity")
    wind_ms = cur_details.get("wind_speed")
    gusts_ms = cur_details.get("wind_speed_of_gust")
    feels_like_c = _apparent_temp_c(
        float(temp_c) if isinstance(temp_c, int | float) else None,
        float(humidity_pct) if isinstance(humidity_pct, int | float) else None,
        float(wind_ms) if isinstance(wind_ms, int | float) else None,
    )

    hourly_forecast: list[dict[str, Any]] = []
    seen_times: set[datetime] = set()
    max_horizon = t0 + timedelta(hours=24, minutes=30)
    for step in range(8):
        target_dt = t0 + timedelta(hours=3 * step)
        match_entry = next(
            (
                (dt, d)
                for dt, d in parsed
                if dt >= target_dt and dt <= max_horizon and dt not in seen_times
            ),
            None,
        )
        if match_entry is None:
            continue
        s_dt, s_data = match_entry
        seen_times.add(s_dt)
        s_details = (s_data.get("instant") or {}).get("details") or {}
        s_next = s_data.get("next_1_hours") or s_data.get("next_6_hours") or {}
        s_code = _met_symbol_to_wmo((s_next.get("summary") or {}).get("symbol_code"))
        s_precip = (s_next.get("details") or {}).get("precipitation_amount")
        hourly_forecast.append(
            {
                "time": s_dt.strftime("%H:%M"),
                "temp_c": s_details.get("air_temperature"),
                "precip_prob_pct": None,
                "precipitation_mm": s_precip,
                "wind_ms": s_details.get("wind_speed"),
                "weather_code": s_code,
                "condition": _describe_wmo(s_code),
            }
        )

    by_day: dict[str, list[dict[str, Any]]] = {}
    for dt, d_data in parsed:
        day_key = dt.date().isoformat()
        if day_key not in by_day and len(by_day) >= forecast_days:
            continue
        by_day.setdefault(day_key, []).append(d_data)

    forecast: list[dict[str, Any]] = []
    for day_str, entries in by_day.items():
        temps: list[float] = []
        winds: list[float] = []
        precip_1h: list[float] = []
        precip_6h: list[float] = []
        codes: list[int] = []
        for e in entries:
            det = (e.get("instant") or {}).get("details") or {}
            if isinstance(det.get("air_temperature"), int | float):
                temps.append(float(det["air_temperature"]))
            if isinstance(det.get("wind_speed"), int | float):
                winds.append(float(det["wind_speed"]))
            n1 = e.get("next_1_hours")
            n6 = e.get("next_6_hours")
            nb = n1 or n6 or {}
            c = _met_symbol_to_wmo((nb.get("summary") or {}).get("symbol_code"))
            if c is not None:
                codes.append(c)
            if isinstance(n1, dict):
                p1 = (n1.get("details") or {}).get("precipitation_amount")
                if isinstance(p1, int | float):
                    precip_1h.append(float(p1))
            elif isinstance(n6, dict):
                p6 = (n6.get("details") or {}).get("precipitation_amount")
                if isinstance(p6, int | float):
                    precip_6h.append(float(p6))

        precip_total: float | None = None
        if precip_1h:
            precip_total = round(sum(precip_1h), 1)
        elif precip_6h:
            precip_total = round(sum(precip_6h), 1)

        day_code: int | None = next((c for c in codes if 51 <= c <= 99), None)
        if day_code is None and codes:
            day_code = codes[0]

        forecast.append(
            {
                "date": day_str,
                "temp_min_c": min(temps) if temps else None,
                "temp_max_c": max(temps) if temps else None,
                "precip_prob_pct": None,
                "precipitation_sum_mm": precip_total,
                "wind_max_ms": max(winds) if winds else None,
                "weather_code": day_code,
                "condition": _describe_wmo(day_code),
            }
        )

    result_data: dict[str, Any] = {
        "status": "ok",
        "city": display_city,
        "country": country,
        "source": "met_norway",
        "current": {
            "temp_c": temp_c,
            "feels_like_c": feels_like_c,
            "humidity_pct": humidity_pct,
            "wind_ms": wind_ms,
            "wind_gusts_ms": gusts_ms,
            "precipitation_mm": cur_precip,
            "weather_code": cur_code,
            "condition": _describe_wmo(cur_code),
        },
        "hourly_next_24h": hourly_forecast,
        "daily": forecast,
    }
    outfit_tag, outfit_text = build_outfit_advice(result_data)
    result_data["outfit_advice"] = {"tag": outfit_tag, "text": outfit_text}
    return result_data
