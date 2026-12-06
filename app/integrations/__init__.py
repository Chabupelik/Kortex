"""External service integrations (OpenAI, web search, weather, VPS/Docker, etc.)."""

from app.integrations.openai_client import OpenAIClient

__all__ = ["OpenAIClient"]
