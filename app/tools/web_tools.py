from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.integrations.weather import WeatherIntegration
from app.integrations.web import WebIntegration
from app.tools.registry import ToolContext, ToolRegistry


class WebSearchArgs(BaseModel):
    query: str = Field(description="Clean web search query")
    max_results: int = Field(default=5, ge=1, le=8, description="Max results")
    freshness: Literal["day", "week", "month"] | None = Field(
        default=None,
        description="Optional recency filter: 'day', 'week', or 'month'",
    )


class NewsSearchArgs(BaseModel):
    query: str = Field(
        description=(
            "Clean topic, keywords, or city name (no filler words like 'latest' or 'news')"
        )
    )
    days: int = Field(
        default=2,
        ge=1,
        le=30,
        description="How many recent days to cover (default 2 for fresh news)",
    )
    language: Literal["ru", "en"] | None = Field(
        default=None,
        description="News feed language ('ru' or 'en'; defaults to user's configured language)",
    )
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
        return await web_integration.search(
            args.query,
            max_results=args.max_results,
            freshness=args.freshness,
        )

    async def _search_news(
        ctx: ToolContext,
        args: NewsSearchArgs,
    ) -> dict[str, Any]:
        _ = ctx
        return await web_integration.search_news(
            args.query,
            max_results=args.max_results,
            days=args.days,
            language=args.language or web_integration.user_language,
        )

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
        description="General web search for docs, facts, and articles.",
        args_schema=WebSearchArgs,
        handler=_web_search,
        domain="web",
    )
    registry.register(
        name="search_news",
        description="Search fresh breaking news and recent events by clean topic or city.",
        args_schema=NewsSearchArgs,
        handler=_search_news,
        domain="web",
    )
    registry.register(
        name="fetch_url",
        description="Read text from a web URL (including YouTube video metadata and subtitles).",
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
