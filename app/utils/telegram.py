from __future__ import annotations

from aiogram import types

TELEGRAM_MAX_MESSAGE_LENGTH = 4096


def split_message(
    text: str,
    max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    if not text:
        return [""]
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break

        split_at = remaining.rfind("\n", 0, max_length)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at <= 0:
            split_at = max_length

        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    return [chunk for chunk in chunks if chunk] or [text[:max_length]]


async def answer_long(
    message: types.Message,
    text: str,
    parse_mode: str | None = None,
) -> None:
    for chunk in split_message(text):
        await message.answer(chunk, parse_mode=parse_mode)
