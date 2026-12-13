from __future__ import annotations

import io
import os
import zipfile
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from aiogram import Bot, types
from aiogram.enums import ParseMode
from docx import Document
from openpyxl import Workbook
from PIL import Image

from app.integrations.weather import WeatherIntegration, build_outfit_advice
from app.integrations.web import (
    WebIntegration,
    _validate_public_url,
    extract_youtube_video_id,
)
from app.routers.chat import handle_document_message, handle_photo_message
from app.schemas.assistant import LLMCompletion
from app.services.assistant_service import AssistantService
from app.services.code_runner_service import CodeRunnerService
from app.services.newspaper_renderer import (
    HourlySlotData,
    NewsCardItem,
    NewspaperIssueData,
    NewspaperRenderer,
    OverviewCardData,
    OverviewWeatherData,
    _clean_text,
    _format_date_pill,
)
from app.utils.documents import (
    extract_document_text,
    guess_image_mime,
    is_image_document,
)


class _MediaLLMClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.reply = "Готово"

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        _ = (temperature, tool_choice, response_format)
        self.calls.append(
            {"messages": messages, "tools": tools, "model_override": model_override}
        )
        return LLMCompletion(content=self.reply)

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str = "ru",
    ) -> str:
        return ""


def test_validate_public_url_blocks_ssrf() -> None:
    assert (
        _validate_public_url("https://example.com/path»") == "https://example.com/path"
    )

    for bad in (
        "ftp://example.com/file",
        "http://localhost:8000/admin",
        "http://127.0.0.1:5432",
        "http://10.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data",
    ):
        with pytest.raises(ValueError):
            _validate_public_url(bad)


async def test_web_search_falls_back_to_ddgs() -> None:
    web = WebIntegration(tavily_api_key="")
    fake_ddgs_instance = MagicMock()
    fake_ddgs_instance.__enter__.return_value = fake_ddgs_instance
    fake_ddgs_instance.text.return_value = [
        {"title": "Kortex Docs", "href": "https://example.com", "body": "Snippet"}
    ]

    with patch("app.integrations.web.DDGS", return_value=fake_ddgs_instance):
        res = await web.search("kortex", max_results=3)

    assert res["source"] == "duckduckgo"
    assert res["results"][0]["title"] == "Kortex Docs"

    from ddgs.exceptions import DDGSException

    fake_ddgs_instance.text.side_effect = DDGSException("No results found.")
    with patch("app.integrations.web.DDGS", return_value=fake_ddgs_instance):
        empty_res = await web.search("github.com/missing/repo", max_results=3)
    assert empty_res == {"source": "duckduckgo", "results": []}


async def test_web_search_news_uses_google_news_rss_sorted_by_freshness() -> None:
    web = WebIntegration(tavily_api_key="")
    now = datetime.now(UTC)
    newer_dt = now - timedelta(hours=2)
    older_dt = now - timedelta(hours=18)
    stale_dt = now - timedelta(days=10)

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Старая заметка - РИА</title>
    <link>https://example.com/old</link>
    <pubDate>{format_datetime(stale_dt)}</pubDate>
    <source url="https://example.com">РИА</source>
  </item>
  <item>
    <title>Открытие новой станции метро в Казани - Город ТВ</title>
    <link>https://example.com/metro</link>
    <pubDate>{format_datetime(older_dt)}</pubDate>
    <source url="https://example.com">Город ТВ</source>
  </item>
  <item>
    <title>График отключения воды в Казани - Вестник</title>
    <link>https://example.com/water</link>
    <pubDate>{format_datetime(newer_dt)}</pubDate>
    <source url="https://example.com">Вестник</source>
  </item>
</channel></rss>""".encode()

    rss_resp = MagicMock()
    rss_resp.raise_for_status = MagicMock()
    rss_resp.content = rss_xml

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get = AsyncMock(return_value=rss_resp)

    with patch("app.integrations.web.httpx.AsyncClient", return_value=mock_client):
        res = await web.search_news("Казань", max_results=5, days=2, language="ru")

    assert res["source"] == "google_news_rss"
    assert res["topic"] == "news"
    titles = [item["title"] for item in res["results"]]
    assert titles == [
        "График отключения воды в Казани",
        "Открытие новой станции метро в Казани",
    ]
    assert res["results"][0]["source"] == "Вестник"
    assert res["results"][0]["published_at"]


async def test_web_search_news_falls_back_to_ddgs_news_when_rss_empty() -> None:
    web = WebIntegration(tavily_api_key="")
    now = datetime.now(UTC)

    fake_ddgs_instance = MagicMock()
    fake_ddgs_instance.__enter__.return_value = fake_ddgs_instance
    fake_ddgs_instance.news.return_value = [
        {
            "title": "Срочная новость сегодня",
            "source": "РБК",
            "url": "https://example.com/rbc",
            "date": (now - timedelta(hours=1)).isoformat(),
            "body": "Подробности",
        }
    ]

    with (
        patch.object(web, "_search_google_news_rss", new=AsyncMock(return_value=[])),
        patch("app.integrations.web.DDGS", return_value=fake_ddgs_instance),
    ):
        res = await web.search_news("Москва", max_results=4, days=2, language="ru")

    assert res["source"] == "duckduckgo_news"
    assert res["results"][0]["title"] == "Срочная новость сегодня"
    assert fake_ddgs_instance.news.call_args.kwargs["timelimit"] == "d"


async def test_fetch_news_digest_filters_fresh_and_aggregates_sections() -> None:
    web = WebIntegration(
        tavily_api_key="",
        city_rss_urls=[
            "https://example.com/local-a.xml",
            "https://example.com/local-b.xml",
        ],
    )
    now = datetime.now(UTC)

    async def _fake_feed(
        url: str, *, source_name: str = "", limit: int = 15
    ) -> list[dict[str, Any]]:
        _ = limit
        if "world" in url or "bbc" in url or "rss.dw.com" in url:
            return [
                {
                    "title": f"Мир от {source_name}",
                    "url": f"https://example.com/world/{source_name}",
                    "source": source_name,
                    "published_at": (now - timedelta(hours=3)).isoformat(),
                    "content": "Мировая повестка",
                    "_ts": now - timedelta(hours=3),
                }
            ]
        if url == "https://example.com/local-a.xml":
            return [
                {
                    "title": "В Казани запустили новый трамвай",
                    "url": "https://example.com/city/tram",
                    "source": "Город ТВ",
                    "published_at": (now - timedelta(hours=2)).isoformat(),
                    "content": "Подробности городского маршрута.",
                    "_ts": now - timedelta(hours=2),
                }
            ]
        if url == "https://example.com/local-b.xml":
            return [
                {
                    "title": "Областной форум прошёл в соседнем районе",
                    "url": "https://example.com/region",
                    "source": "Регион",
                    "published_at": (now - timedelta(hours=1)).isoformat(),
                    "content": "Детали мероприятия.",
                    "_ts": now - timedelta(hours=1),
                }
            ]
        return [
            {
                "title": f"Россия от {source_name}",
                "url": f"https://example.com/ru/{source_name}",
                "source": source_name,
                "published_at": (now - timedelta(hours=2)).isoformat(),
                "content": "События РФ",
                "_ts": now - timedelta(hours=2),
            },
            {
                "title": "Протухшая статья",
                "url": "https://example.com/stale",
                "source": source_name,
                "published_at": (now - timedelta(days=5)).isoformat(),
                "content": "Старьё",
                "_ts": now - timedelta(days=5),
            },
        ]

    city_search = {
        "source": "google_news_rss",
        "results": [
            {
                "title": "В Казани открыли ярмарку",
                "url": "https://example.com/kzn",
                "source": "Портал",
                "published_at": (now - timedelta(hours=4)).isoformat(),
                "content": "",
            },
            {
                "title": "Архив Казани",
                "url": "https://example.com/kzn-old",
                "source": "Архив",
                "published_at": (now - timedelta(days=6)).isoformat(),
                "content": "",
            },
        ],
    }

    with (
        patch.object(web, "fetch_rss_feed", side_effect=_fake_feed),
        patch.object(web, "search_news", new=AsyncMock(return_value=city_search)),
    ):
        digest = await web.fetch_news_digest("Казань", per_section=6)

    assert len(digest["world"]) == 3
    assert len(digest["russia"]) == 4
    assert all(item["title"] != "Протухшая статья" for item in digest["russia"])
    city_titles = [item["title"] for item in digest["city"]]
    assert "В Казани запустили новый трамвай" in city_titles
    assert "В Казани открыли ярмарку" in city_titles
    assert "Архив Казани" not in city_titles
    assert city_titles.index("В Казани открыли ярмарку") < city_titles.index(
        "Областной форум прошёл в соседнем районе"
    )

    with (
        patch.object(web, "fetch_rss_feed", side_effect=_fake_feed),
        patch.object(web, "search_news", new=AsyncMock(return_value=city_search)),
        patch.object(
            web, "enrich_news_items", side_effect=lambda items, **kw: items
        ) as enrich_spy,
    ):
        await web.fetch_news_digest("Казань", per_section=6, enrich=True)
    assert enrich_spy.await_count == 3

    # Schemeless domain should normalize to https:// before public URL validation
    page_resp = MagicMock()
    page_resp.raise_for_status = MagicMock()
    page_resp.headers = {"content-type": "text/plain"}
    page_resp.encoding = "utf-8"
    page_resp.url = "https://github.com/example/repo"
    page_resp.content = b"Project README"
    page_client = AsyncMock()
    page_client.__aenter__.return_value = page_client
    page_client.get = AsyncMock(return_value=page_resp)
    with (
        patch(
            "app.integrations.web._validate_public_url", side_effect=lambda u: u
        ) as v_spy,
        patch("app.integrations.web.httpx.AsyncClient", return_value=page_client),
    ):
        fetched = await web.fetch_url("github.com/example/repo")
    v_spy.assert_called_once_with("https://github.com/example/repo")
    assert fetched["content"] == "Project README"


async def test_web_enrich_news_items_and_download_images() -> None:
    web = WebIntegration(tavily_api_key="")
    items = [
        {
            "title": "Переговоры по саммиту",
            "url": "https://example.com/article1",
            "source": "Издание",
            "published_at": datetime.now(UTC).isoformat(),
            "content": "Короткий тизер",
            "image_url": "",
        }
    ]
    html_page = (
        "<html><head>"
        '<meta content="https://cdn.example.com/pic.jpg" property="og:image">'
        "</head><body><article><p>Полный текст статьи: стороны договорились о "
        "конкретных шагах, цифрах и сроках проведения встречи в следующем месяце.</p>"
        "</article></body></html>"
    )
    art_resp = MagicMock()
    art_resp.raise_for_status = MagicMock()
    art_resp.headers = {"content-type": "text/html; charset=utf-8"}
    art_resp.encoding = "utf-8"
    art_resp.url = "https://example.com/article1"
    art_resp.content = html_page.encode("utf-8")

    img_resp = MagicMock()
    img_resp.raise_for_status = MagicMock()
    img_resp.headers = {"content-type": "image/jpeg"}
    img_resp.content = b"fake-jpeg-bytes"

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get = AsyncMock(side_effect=[art_resp, img_resp])

    with (
        patch(
            "app.integrations.web._validate_public_url",
            side_effect=lambda u: u,
        ),
        patch("app.integrations.web.httpx.AsyncClient", return_value=mock_client),
    ):
        enriched = await web.enrich_news_items(items, max_items=3)
        downloaded = await web.download_images([enriched[0]["image_url"]])

    assert "конкретных шагах" in enriched[0]["content"]
    assert enriched[0]["image_url"] == "https://cdn.example.com/pic.jpg"
    assert downloaded == {"https://cdn.example.com/pic.jpg": b"fake-jpeg-bytes"}


async def test_weather_integration_formats_forecast_and_brief() -> None:
    weather = WeatherIntegration(default_city="Moscow", timezone_name="Europe/Moscow")

    geo_resp = MagicMock()
    geo_resp.raise_for_status = MagicMock()
    geo_resp.json.return_value = {
        "results": [
            {
                "name": "Москва",
                "country": "Россия",
                "latitude": 55.75,
                "longitude": 37.62,
            }
        ]
    }

    forecast_resp = MagicMock()
    forecast_resp.raise_for_status = MagicMock()
    forecast_resp.json.return_value = {
        "current": {
            "time": "2026-12-06T17:00",
            "temperature_2m": -2.5,
            "apparent_temperature": -6.0,
            "wind_speed_10m": 4.2,
            "precipitation": 0.0,
            "weather_code": 71,
        },
        "hourly": {
            "time": [
                "2026-12-06T16:00",
                "2026-12-06T17:00",
                "2026-12-06T18:00",
                "2026-12-06T19:00",
                "2026-12-06T20:00",
                "2026-12-06T21:00",
            ],
            "temperature_2m": [-2.0, -2.5, -3.0, -3.5, -4.0, -4.5],
            "precipitation_probability": [10, 20, 30, 40, 50, 40],
            "wind_speed_10m": [3.0, 4.2, 4.0, 3.8, 3.5, 3.2],
            "weather_code": [3, 71, 71, 71, 73, 73],
        },
        "daily": {
            "time": ["2026-12-06"],
            "temperature_2m_min": [-4.0],
            "temperature_2m_max": [-1.0],
            "precipitation_probability_max": [60],
            "weather_code": [71],
        },
    }

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get = AsyncMock(
        side_effect=[geo_resp, forecast_resp, geo_resp, forecast_resp]
    )

    with patch("app.integrations.weather.httpx.AsyncClient", return_value=mock_client):
        full = await weather.get_weather(days=1)
        brief = await weather.format_brief_today()

    assert full["hourly_next_24h"][0]["time"] == "17:00"
    assert full["hourly_next_24h"][1]["time"] == "20:00"
    assert "Москва" in brief

    geo_latin = MagicMock()
    geo_latin.raise_for_status = MagicMock()
    geo_latin.json.return_value = {
        "results": [
            {
                "name": "Kazan’",
                "country": "Россия",
                "latitude": 55.79,
                "longitude": 49.12,
            }
        ]
    }
    mock_client.get = AsyncMock(side_effect=[geo_latin, forecast_resp])
    weather_ru = WeatherIntegration(
        default_city="Казань", timezone_name="Europe/Moscow"
    )
    with patch("app.integrations.weather.httpx.AsyncClient", return_value=mock_client):
        _, resolved_city = await weather_ru.get_brief_today_with_city()
    assert resolved_city == "Казань"
    assert "-2.5°C" in brief
    assert "небольшой снег" in brief
    assert "Днём:" in brief
    assert "Осадки:" in brief
    assert "По часам:" in brief
    assert "Что надеть:" in brief

    # Verify practical clothing tiers across frost, windy rain, and warm swings
    frost_tag, frost_text = build_outfit_advice(
        {
            "current": {
                "temp_c": -9.7,
                "feels_like_c": -14.8,
                "wind_ms": 3.4,
                "wind_gusts_ms": 9.3,
                "weather_code": 77,
            },
            "hourly_next_24h": [{"weather_code": 71, "wind_ms": 4.0}],
            "daily": [{"temp_min_c": -10.0, "temp_max_c": -8.2, "weather_code": 77}],
        }
    )
    assert "МОРОЗНО" in frost_tag
    assert "пуховик" in frost_text.lower()
    assert "если нет" not in frost_text.lower()

    rain_tag, rain_text = build_outfit_advice(
        {
            "current": {
                "temp_c": 4.0,
                "feels_like_c": 1.0,
                "wind_ms": 6.0,
                "wind_gusts_ms": 11.0,
                "weather_code": 63,
            },
            "hourly_next_24h": [{"weather_code": 63, "wind_ms": 7.0}],
            "daily": [{"temp_min_c": 2.0, "temp_max_c": 12.0, "weather_code": 63}],
        }
    )
    assert "ДОЖДЬ" in rain_tag
    assert "капюшон" in rain_text.lower()
    assert "слоями" in rain_text.lower()

    dry_brief = weather.format_brief_from_data(
        {
            "status": "ok",
            "city": "Москва",
            "current": {
                "temp_c": 18.0,
                "feels_like_c": 18.0,
                "wind_ms": 2.0,
                "weather_code": 0,
                "condition": "ясно",
            },
            "hourly_next_24h": [
                {
                    "time": "12:00",
                    "temp_c": 19.0,
                    "precip_prob_pct": 0,
                    "weather_code": 0,
                    "condition": "ясно",
                }
            ],
            "daily": [
                {
                    "temp_min_c": 12.0,
                    "temp_max_c": 21.0,
                    "precip_prob_pct": 0,
                    "weather_code": 0,
                    "condition": "ясно",
                }
            ],
        }
    )
    assert "без осадков" in dry_brief


async def test_weather_retries_on_503_and_falls_back_to_met_norway() -> None:
    weather = WeatherIntegration(default_city="Moscow", timezone_name="Europe/Moscow")

    geo_resp = MagicMock()
    geo_resp.raise_for_status = MagicMock()
    geo_resp.json.return_value = {
        "results": [
            {
                "name": "Москва",
                "country": "Россия",
                "latitude": 55.75,
                "longitude": 37.62,
            }
        ]
    }

    open_meteo_ok = MagicMock()
    open_meteo_ok.raise_for_status = MagicMock()
    open_meteo_ok.json.return_value = {
        "current": {
            "time": "2026-12-10T08:00",
            "temperature_2m": -4.0,
            "apparent_temperature": -8.5,
            "wind_speed_10m": 3.5,
            "precipitation": 0.0,
            "weather_code": 3,
        },
        "hourly": {
            "time": [],
            "temperature_2m": [],
            "precipitation_probability": [],
            "weather_code": [],
            "wind_speed_10m": [],
        },
        "daily": {
            "time": ["2026-12-10"],
            "temperature_2m_min": [-6.0],
            "temperature_2m_max": [-2.0],
            "precipitation_probability_max": [15],
            "weather_code": [3],
        },
    }

    req_503 = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    http_503 = httpx.Response(503, request=req_503)
    resp_503 = MagicMock()
    resp_503.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Service Unavailable", request=req_503, response=http_503
    )

    met_resp = MagicMock()
    met_resp.raise_for_status = MagicMock()
    met_resp.json.return_value = {
        "properties": {
            "timeseries": [
                {
                    "time": "2026-12-10T05:00:00Z",
                    "data": {
                        "instant": {
                            "details": {
                                "air_temperature": -4.0,
                                "relative_humidity": 88.0,
                                "wind_speed": 4.5,
                                "wind_speed_of_gust": 9.0,
                            }
                        },
                        "next_1_hours": {
                            "summary": {"symbol_code": "lightsnow_day"},
                            "details": {"precipitation_amount": 0.4},
                        },
                    },
                },
                {
                    "time": "2026-12-10T08:00:00Z",
                    "data": {
                        "instant": {
                            "details": {
                                "air_temperature": -3.0,
                                "relative_humidity": 85.0,
                                "wind_speed": 4.0,
                            }
                        },
                        "next_1_hours": {
                            "summary": {"symbol_code": "cloudy"},
                            "details": {"precipitation_amount": 0.0},
                        },
                    },
                },
            ]
        }
    }

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get = AsyncMock(
        side_effect=[
            geo_resp,
            resp_503,
            open_meteo_ok,
            geo_resp,
            resp_503,
            resp_503,
            resp_503,
            met_resp,
        ]
    )

    with (
        patch("app.integrations.weather.httpx.AsyncClient", return_value=mock_client),
        patch(
            "app.integrations.weather.asyncio.sleep", new_callable=AsyncMock
        ) as sleep_mock,
    ):
        recovered = await weather.get_weather(days=1)
        fallback = await weather.get_weather(days=1)

    assert recovered["status"] == "ok"
    assert recovered["source"] == "open_meteo"
    assert sleep_mock.await_count == 3

    assert fallback["status"] == "ok"
    assert fallback["source"] == "met_norway"
    assert fallback["current"]["condition"] == "небольшой снег"
    assert isinstance(fallback["current"]["feels_like_c"], float)
    assert fallback["current"]["feels_like_c"] < -4.0
    assert fallback["outfit_advice"]["text"]

    brief = weather.format_brief_from_data(fallback)
    assert "Москва" in brief
    assert "Днём:" in brief
    assert "Осадки:" in brief
    assert "По часам:" in brief
    assert "Что надеть:" in brief


async def test_code_runner_executes_isolated_and_enforces_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KORTEX_SECRET_LEAK_CHECK", "should_not_leak")
    runner = CodeRunnerService(timeout_seconds=0.4)

    ok_res = await runner.run(
        "import os, pathlib\n"
        "print(2 + 2 * 2, os.environ.get('KORTEX_SECRET_LEAK_CHECK', 'clean'), "
        "pathlib.Path.cwd().name.startswith('kortex_py_'))"
    )
    assert ok_res["status"] == "ok"
    assert ok_res["stdout"] == "6 clean True"
    assert os.environ.get("KORTEX_SECRET_LEAK_CHECK") == "should_not_leak"

    timeout_res = await runner.run("import time\ntime.sleep(2)")
    assert timeout_res["status"] == "timeout"


def test_document_parsers_and_image_detection() -> None:
    assert is_image_document("image/png", "shot.bin") is True
    assert is_image_document(None, "screen.png") is True
    assert is_image_document("application/pdf", "doc.pdf") is False
    assert guess_image_mime(None, "photo.webp") == "image/webp"

    assert extract_document_text(b"print('hello')\n", "app.py") == "print('hello')"

    docx_buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph("Отчёт по проекту Kortex")
    doc.save(docx_buf)
    assert "Отчёт по проекту Kortex" in extract_document_text(
        docx_buf.getvalue(), "notes.docx"
    )

    xlsx_buf = io.BytesIO()
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Бюджет"
    ws.append(["Статья", "Сумма"])
    ws.append(["VPS", 1200])
    wb.save(xlsx_buf)
    parsed_xlsx = extract_document_text(xlsx_buf.getvalue(), "budget.xlsx")
    assert "[Лист: Бюджет]" in parsed_xlsx
    assert "VPS | 1200" in parsed_xlsx

    pptx_buf = io.BytesIO()
    with zipfile.ZipFile(pptx_buf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:txBody>"
                "<a:p><a:r><a:t>Общие требования</a:t></a:r></a:p>"
                "<a:p><a:r><a:t>Срок сдачи: </a:t></a:r><a:r><a:t>пятница</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            ),
        )
    parsed_pptx = extract_document_text(pptx_buf.getvalue(), "reqs.pptx")
    assert "[Слайд 1]" in parsed_pptx
    assert "Общие требования" in parsed_pptx
    assert "Срок сдачи: пятница" in parsed_pptx


async def test_photo_and_document_handlers_with_vision_override() -> None:
    llm = _MediaLLMClient()
    service = AssistantService(
        llm, vision_model="meta-llama/llama-4-scout-17b-16e-instruct"
    )

    bot = MagicMock(spec=Bot)

    async def _download_fake(file: Any, destination: io.BytesIO) -> io.BytesIO:
        destination.write(b"fake-bytes")
        destination.seek(0)
        return destination

    bot.download = AsyncMock(side_effect=_download_fake)

    photo_msg = MagicMock(spec=types.Message)
    photo_msg.bot = bot
    photo_msg.from_user = SimpleNamespace(
        id=101, full_name="Максим", username=None, language_code="ru"
    )
    photo_msg.chat = SimpleNamespace(type="private")
    photo_msg.reply_to_message = None
    photo_msg.caption = "Что за ошибка на скрине?"
    photo_msg.photo = [SimpleNamespace(file_id="p1", file_size=500)]
    photo_msg.answer = AsyncMock()

    await handle_photo_message(photo_msg, service)
    photo_msg.answer.assert_awaited_once_with("Готово", parse_mode=ParseMode.HTML)
    assert llm.calls[0]["model_override"] == "meta-llama/llama-4-scout-17b-16e-instruct"
    user_payload = llm.calls[0]["messages"][-1]["content"]
    assert user_payload[0]["text"] == "Что за ошибка на скрине?"
    assert user_payload[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    async def _download_txt(file: Any, destination: io.BytesIO) -> io.BytesIO:
        destination.write(b"ERROR 500: DB connection refused")
        destination.seek(0)
        return destination

    bot.download = AsyncMock(side_effect=_download_txt)
    doc_msg = MagicMock(spec=types.Message)
    doc_msg.bot = bot
    doc_msg.from_user = SimpleNamespace(
        id=101, full_name="Максим", username=None, language_code="ru"
    )
    doc_msg.chat = SimpleNamespace(type="private")
    doc_msg.reply_to_message = None
    doc_msg.caption = "Глянь лог"
    doc_msg.document = SimpleNamespace(
        file_name="server.log",
        mime_type="text/plain",
        file_size=128,
    )
    doc_msg.answer = AsyncMock()

    await handle_document_message(doc_msg, service)
    doc_msg.answer.assert_awaited_once_with("Готово", parse_mode=ParseMode.HTML)
    assert llm.calls[1]["model_override"] is None
    assert "[Документ: server.log]" in llm.calls[1]["messages"][-1]["content"]
    assert "ERROR 500" in llm.calls[1]["messages"][-1]["content"]


async def test_newspaper_renderer_renders_cards_without_emojis() -> None:
    assert _clean_text("☀️ Погода — +5°C и 100₽ 🔥") == "Погода — +5°C и 100₽"
    pill_now = datetime(2026, 12, 7, 20, 0, tzinfo=UTC)
    assert _format_date_pill("07.12 18:45", pill_now)[0] == "СЕГОДНЯ · 18:45"
    assert _format_date_pill("06.12 21:10", pill_now)[0] == "ВЧЕРА · 21:10"
    assert _format_date_pill("05.12 14:30", pill_now)[0] == "05.12 · 14:30"
    assert _format_date_pill("07.12", pill_now)[0] == "СЕГОДНЯ · 07.12"

    lead_buf = io.BytesIO()
    Image.new("RGB", (640, 360), (29, 78, 216)).save(lead_buf, format="JPEG")

    issue = NewspaperIssueData(
        now=datetime(2026, 12, 7, 8, 0, tzinfo=UTC),
        city_name="Москва",
        world=[
            NewsCardItem(
                title="Ключевая встреча лидеров 🌍",
                date="07.12",
                summary="Стороны договорились о конкретных параметрах соглашения и сроках запуска.",
                source="Коммерсантъ",
                image_bytes=lead_buf.getvalue(),
            ),
            NewsCardItem(
                title="Вторая новость без фото",
                date="06.12",
                summary="Короткая фактологическая выжимка без кликбейта и ссылок.",
                source="BBC",
                image_bytes=None,
            ),
        ],
        russia=[
            NewsCardItem(
                title="Инвестиции в инфраструктуру",
                date="07.12",
                summary="Выделено 12 млрд ₽ на модернизацию транспортных узлов.",
                source="РБК",
                image_bytes=b"not-a-valid-image",
            )
        ],
        city=[
            NewsCardItem(
                title="Запуск нового маршрута",
                date="06.12",
                summary="Интервал движения сократится до 10 минут с понедельника.",
                source="Городской портал",
                image_bytes=None,
            )
        ],
    )

    renderer = NewspaperRenderer()
    pages = await renderer.render_issue(issue)

    assert len(pages) == 3
    names = [name for name, _ in pages]
    assert names[0].endswith("_world.png")
    assert names[1].endswith("_russia.png")
    assert names[2].endswith("_city.png")

    for idx, (_, raw) in enumerate(pages):
        with Image.open(io.BytesIO(raw)) as img:
            assert img.format == "PNG"
            assert img.width == 1080
            if idx == 0:
                assert img.height >= 700
            else:
                # Corrupt/invalid photo must not leave empty 280px hero padding
                assert 300 <= img.height < 520

    overview_name, overview_raw = await renderer.render_overview(
        OverviewCardData(
            now=datetime(2026, 12, 7, 8, 0, tzinfo=UTC),
            city_name="Москва",
            weather=OverviewWeatherData(
                city="Москва",
                temp_c="-9.7",
                feels_like_c="-14.8",
                condition="пасмурно",
                wind_ms="3.4",
                wind_gusts_ms="9.3",
                humidity_pct="94",
                day_range_c="-10…-8.2°C",
                day_condition="снежная крупа",
                precip_summary="небольшой снег (с 12:00 до 18:00, вероятность до 95%, ~2.4 мм)",
                has_precip=True,
                hourly_slots=[
                    HourlySlotData("09:00", "-9.6", "пасмурно", False),
                    HourlySlotData("12:00", "-8.4", "небольшой снег", True),
                    HourlySlotData("15:00", "-8.2", "небольшой снег", True),
                    HourlySlotData("18:00", "-9.1", "небольшой снег", True),
                    HourlySlotData("21:00", "-9.8", "пасмурно", False),
                ],
                outfit_tag="МОРОЗНО · СНЕГ",
                outfit_advice="Зимний пуховик с капюшоном, свитер и плотные джинсы. Шапка, шарф, перчатки и зимняя обувь с нескользящей подошвой.",
            ),
            reminders=["09:30 — Созвон по проекту"],
            tasks=["#1 [Kortex] Выкатить релиз 🚀"],
        )
    )
    assert overview_name == "kortex_0_briefing.png"
    with Image.open(io.BytesIO(overview_raw)) as ov_img:
        assert ov_img.format == "PNG"
        assert ov_img.width == 1080
        assert 650 <= ov_img.height <= 1600

    # Pagination: 6 items in one section must split across 2 pages (_p2.png)
    paginated_issue = NewspaperIssueData(
        now=datetime(2026, 12, 7, 20, 0, tzinfo=UTC),
        city_name="Москва",
        world=[
            NewsCardItem(
                title=f"Мировая новость #{idx}",
                date="07.12",
                summary="Краткая фактологическая выжимка события для проверки пагинации.",
                source="РБК",
                image_bytes=lead_buf.getvalue() if idx == 1 else None,
            )
            for idx in range(1, 7)
        ],
    )
    paginated_pages = await renderer.render_issue(paginated_issue)
    assert [name for name, _ in paginated_pages] == [
        "kortex_1_world.png",
        "kortex_1_world_p2.png",
    ]
    for _, raw_page in paginated_pages:
        with Image.open(io.BytesIO(raw_page)) as pg_img:
            assert pg_img.width == 1080
            assert pg_img.height <= 2000


async def test_fetch_url_youtube_extracts_metadata_and_subtitles_and_oembed_fallback() -> (
    None
):
    assert (
        extract_youtube_video_id(
            "https://youtube.com/shorts/6__v0mBSFRw?is=HJN56J-1qNL2ZxFD"
        )
        == "6__v0mBSFRw"
    )
    assert (
        extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        == "dQw4w9WgXcQ"
    )
    assert (
        extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=12") == "dQw4w9WgXcQ"
    )
    assert (
        extract_youtube_video_id("https://m.youtube.com/live/6__v0mBSFRw")
        == "6__v0mBSFRw"
    )
    assert extract_youtube_video_id("https://example.com/shorts/6__v0mBSFRw") is None

    web = WebIntegration()

    # Case 1: InnerTube returns videoDetails + Russian ASR XML transcript
    player_resp = MagicMock()
    player_resp.status_code = 200
    player_resp.json.return_value = {
        "videoDetails": {
            "title": "Тестовый Shorts",
            "author": "TestChannel",
            "lengthSeconds": "15",
            "shortDescription": "Короткое описание ролика",
        },
        "captions": {
            "playerCaptionsTracklistRenderer": {
                "captionTracks": [
                    {
                        "languageCode": "en",
                        "kind": "asr",
                        "baseUrl": "https://www.youtube.com/api/timedtext?v=6__v0mBSFRw&lang=en",
                    },
                    {
                        "languageCode": "ru",
                        "kind": "asr",
                        "baseUrl": "https://www.youtube.com/api/timedtext?v=6__v0mBSFRw&lang=ru",
                    },
                ]
            }
        },
    }
    caption_resp = MagicMock()
    caption_resp.status_code = 200
    caption_resp.text = (
        '<?xml version="1.0" encoding="utf-8"?>'
        "<timedtext><body>"
        "<p>Привет &amp; добро пожаловать</p><p>Это разбор видео</p>"
        "</body></timedtext>"
    )

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=player_resp)
    mock_client.get = AsyncMock(return_value=caption_resp)
    mock_client_cm = MagicMock()
    mock_client_cm.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client_cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("app.integrations.web._validate_public_url", side_effect=lambda u: u),
        patch("app.integrations.web.httpx.AsyncClient", return_value=mock_client_cm),
    ):
        res = await web.fetch_url(
            "https://youtube.com/shorts/6__v0mBSFRw?is=HJN56J-1qNL2ZxFD"
        )

    assert res["url"] == "https://www.youtube.com/watch?v=6__v0mBSFRw"
    assert "YouTube видео: Тестовый Shorts" in res["content"]
    assert "Канал: TestChannel" in res["content"]
    assert "Длительность: 0:15" in res["content"]
    assert "Короткое описание ролика" in res["content"]
    assert "Субтитры (ru): Привет & добро пожаловать Это разбор видео" in res["content"]
    called_cap_url = mock_client.get.await_args.args[0]
    assert "lang=ru" in called_cap_url

    # Case 2: InnerTube fails -> falls back to oEmbed and stops retries
    bad_player_resp = MagicMock()
    bad_player_resp.status_code = 403
    oembed_resp = MagicMock()
    oembed_resp.status_code = 200
    oembed_resp.json.return_value = {
        "title": "Видео без субтитров",
        "author_name": "Creator",
    }
    mock_client_fb = AsyncMock()
    mock_client_fb.post = AsyncMock(return_value=bad_player_resp)
    mock_client_fb.get = AsyncMock(return_value=oembed_resp)
    mock_client_fb_cm = MagicMock()
    mock_client_fb_cm.__aenter__ = AsyncMock(return_value=mock_client_fb)
    mock_client_fb_cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("app.integrations.web._validate_public_url", side_effect=lambda u: u),
        patch("app.integrations.web.httpx.AsyncClient", return_value=mock_client_fb_cm),
    ):
        fb_res = await web.fetch_url("https://youtu.be/dQw4w9WgXcQ")

    assert fb_res["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert "YouTube видео: Видео без субтитров" in fb_res["content"]
    assert "Канал: Creator" in fb_res["content"]
    assert "НЕ пытайся повторно открывать" in fb_res["content"]
