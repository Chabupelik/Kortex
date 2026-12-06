from __future__ import annotations

import io
import os
import zipfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiogram import Bot, types
from aiogram.enums import ParseMode
from docx import Document
from openpyxl import Workbook

from app.integrations.weather import WeatherIntegration
from app.integrations.web import WebIntegration, _validate_public_url
from app.routers.chat import handle_document_message, handle_photo_message
from app.schemas.assistant import LLMCompletion
from app.services.assistant_service import AssistantService
from app.services.code_runner_service import CodeRunnerService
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
    assert "-2.5°C" in brief
    assert "небольшой снег" in brief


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
