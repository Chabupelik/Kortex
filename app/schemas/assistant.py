from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class UserContext(BaseModel):
    user_id: int
    full_name: str = ""
    username: str | None = None
    language_code: str | None = None
    chat_type: str | None = None
    input_mode: Literal["text", "voice"] = "text"
    reply_to_text: str | None = None


class ToolCallInfo(BaseModel):
    id: str
    name: str
    arguments: str


class LLMCompletion(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)
    raw_message: dict[str, Any] = Field(default_factory=dict)


class AssistantReply(BaseModel):
    text: str
    transcribed_text: str | None = None
    tool_calls_used: int = 0
