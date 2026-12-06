from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.integrations.weather import WeatherIntegration
from app.integrations.web import WebIntegration
from app.tools.registry import ToolContext, ToolRegistry


class WebSearchArgs(BaseModel):
    query: str = Field(description="Search query")
    max_results: int = Field(default=5, ge=1, le=8, description="Max results")


class FetchUrlArgs(BaseModel):
    url: str = Field(description="http/https URL")


class GetWeatherArgs(BaseModel):
    city: str | None = Field(default=None, description="City name")
    days: int = Field(default=3, ge=1, le=7, description="Forecast days")


def register_web_tools(
    registry: ToolRegistry,
    web_integration: WebIntegration,
    weather_integration: WeatherIntegration,
) -> None:
    async def _web_search(
        ctx: ToolContext,
        args: WebSearchArgs,
    ) -> dict[str, Any]:
        _ = ctx
        return await web_integration.search(args.query, max_results=args.max_results)

    async def _fetch_url(
        ctx: ToolContext,
        args: FetchUrlArgs,
    ) -> dict[str, Any]:
        _ = ctx
        return await web_integration.fetch_url(args.url)

    async def _get_weather(
        ctx: ToolContext,
        args: GetWeatherArgs,
    ) -> dict[str, Any]:
        _ = ctx
        return await weather_integration.get_weather(city=args.city, days=args.days)

    registry.register(
        name="web_search",
        description="Search the web for fresh info.",
        args_schema=WebSearchArgs,
        handler=_web_search,
        domain="web",
    )
    registry.register(
        name="fetch_url",
        description="Read text from a web URL.",
        args_schema=FetchUrlArgs,
        handler=_fetch_url,
        domain="web",
    )
    registry.register(
        name="get_weather",
        description="Get current weather and forecast.",
        args_schema=GetWeatherArgs,
        handler=_get_weather,
        domain="web",
    )
