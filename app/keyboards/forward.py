from __future__ import annotations

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

FORWARD_ANALYZE_CALLBACK = "fwd:analyze"
FORWARD_CANCEL_CALLBACK = "fwd:cancel"


def forward_actions_keyboard() -> InlineKeyboardMarkup:
    """Inline keyboard shown after collecting a batch of forwarded messages."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🧠 Разобрать сейчас",
                    callback_data=FORWARD_ANALYZE_CALLBACK,
                ),
                InlineKeyboardButton(
                    text="✖️ Отмена",
                    callback_data=FORWARD_CANCEL_CALLBACK,
                ),
            ]
        ]
    )
