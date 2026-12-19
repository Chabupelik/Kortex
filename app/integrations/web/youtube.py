from __future__ import annotations

import html
import logging
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET

from app.core.config import normalize_user_language
from app.core.prompts import (
    YOUTUBE_NO_CAPTIONS_INSTRUCTION,
    YOUTUBE_NO_METADATA_INSTRUCTION,
)
from app.integrations.web.common import _MAX_FETCH_CHARS, _WHITESPACE_RE

logger = logging.getLogger(__name__)

_YOUTUBE_INNERTUBE_PLAYER = "https://www.youtube.com/youtubei/v1/player"
_YOUTUBE_OEMBED = "https://www.youtube.com/oembed"
_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_ANDROID_CLIENT: dict[str, str] = {
    "clientName": "ANDROID",
    "clientVersion": "20.10.38",
    "hl": "ru",
}
_YOUTUBE_ANDROID_UA = "com.google.android.youtube/20.10.38 (Linux; U; Android 14)"


def extract_youtube_video_id(url: str) -> str | None:
    """Return the 11-char YouTube video ID from watch, shorts, embed, live, or youtu.be URLs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    for prefix in ("www.", "m.", "music."):
        if host.startswith(prefix):
            host = host[len(prefix) :]
            break

    candidate: str | None = None
    segments = [seg for seg in parsed.path.split("/") if seg]
    if host == "youtu.be":
        if segments:
            candidate = segments[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif len(segments) >= 2 and segments[0] in {"shorts", "embed", "live", "v"}:
            candidate = segments[1]

    if candidate and _YOUTUBE_VIDEO_ID_RE.match(candidate):
        return candidate
    return None


def _format_duration_seconds(raw_seconds: Any) -> str:
    try:
        total = int(raw_seconds)
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def _pick_youtube_caption_track(
    tracks: Sequence[dict[str, Any]],
    *,
    preferred_lang: str = "ru",
) -> dict[str, Any] | None:
    valid = [t for t in tracks if isinstance(t, dict) and t.get("baseUrl")]
    if not valid:
        return None

    pref = normalize_user_language(preferred_lang)

    def _priority(track: dict[str, Any]) -> tuple[int, int]:
        lang = str(track.get("languageCode") or "").lower()
        is_asr = str(track.get("kind") or "").lower() == "asr"
        is_pref = lang == pref or lang.startswith(f"{pref}-")
        is_ru = lang == "ru" or lang.startswith("ru-")
        is_en = lang == "en" or lang.startswith("en-")
        if is_pref and not is_asr:
            return (0, 0)
        if is_pref and is_asr:
            return (1, 0)
        if is_ru and not is_asr:
            return (2, 0)
        if is_ru and is_asr:
            return (3, 0)
        if is_en and not is_asr:
            return (4, 0)
        if is_en and is_asr:
            return (5, 0)
        if not is_asr:
            return (6, 0)
        return (7, 0)

    return min(valid, key=_priority)


def _parse_youtube_caption_xml(raw_xml: str) -> str:
    if not raw_xml or not raw_xml.strip():
        return ""
    try:
        root = DefusedET.fromstring(raw_xml)
    except (DefusedET.ParseError, DefusedXmlException):
        return ""
    segments: list[str] = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1].lower()
        if tag not in {"text", "p"}:
            continue
        piece = _WHITESPACE_RE.sub(" ", html.unescape("".join(el.itertext()))).strip()
        if piece:
            segments.append(piece)
    return " ".join(segments)


def _is_trusted_youtube_caption_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        return False
    return (
        host == "youtube.com"
        or host.endswith(".youtube.com")
        or host == "googlevideo.com"
        or host.endswith(".googlevideo.com")
    )


async def fetch_youtube_video(
    video_id: str,
    *,
    user_language: str = "ru",
) -> dict[str, Any]:
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    title = ""
    author = ""
    duration = ""
    description = ""
    caption_lang = ""
    transcript = ""

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        try:
            player_resp = await client.post(
                _YOUTUBE_INNERTUBE_PLAYER,
                json={
                    "videoId": video_id,
                    "context": {
                        "client": {
                            **_YOUTUBE_ANDROID_CLIENT,
                            "hl": user_language,
                        }
                    },
                },
                headers={"User-Agent": _YOUTUBE_ANDROID_UA},
            )
            if player_resp.status_code == 200:
                payload = player_resp.json()
                vd = payload.get("videoDetails") or {}
                title = _WHITESPACE_RE.sub(" ", str(vd.get("title") or "")).strip()
                author = _WHITESPACE_RE.sub(" ", str(vd.get("author") or "")).strip()
                duration = _format_duration_seconds(vd.get("lengthSeconds"))
                description = _WHITESPACE_RE.sub(" ", str(vd.get("shortDescription") or "")).strip()

                tracks = (payload.get("captions") or {}).get(
                    "playerCaptionsTracklistRenderer", {}
                ).get("captionTracks") or []
                track = _pick_youtube_caption_track(tracks, preferred_lang=user_language)
                if track is not None:
                    base_url = str(track.get("baseUrl") or "")
                    caption_lang = str(track.get("languageCode") or "")
                    if _is_trusted_youtube_caption_url(base_url):
                        cap_resp = await client.get(base_url)
                        if cap_resp.status_code == 200:
                            transcript = _parse_youtube_caption_xml(cap_resp.text)
        except Exception:
            logger.debug(
                "YouTube InnerTube fetch failed for video_id=%s",
                video_id,
                exc_info=True,
            )

        if not title:
            try:
                oembed_resp = await client.get(
                    _YOUTUBE_OEMBED,
                    params={"url": canonical_url, "format": "json"},
                )
                if oembed_resp.status_code == 200:
                    oembed = oembed_resp.json()
                    title = _WHITESPACE_RE.sub(" ", str(oembed.get("title") or "")).strip()
                    if not author:
                        author = _WHITESPACE_RE.sub(
                            " ", str(oembed.get("author_name") or "")
                        ).strip()
            except Exception:
                logger.debug(
                    "YouTube oEmbed fallback failed for video_id=%s",
                    video_id,
                    exc_info=True,
                )

    parts: list[str] = []
    if title:
        parts.append(f"YouTube видео: {title}")
    if author:
        parts.append(f"Канал: {author}")
    if duration:
        parts.append(f"Длительность: {duration}")
    if description:
        desc_preview = f"{description[:400].rstrip()}…" if len(description) > 400 else description
        parts.append(f"Описание: {desc_preview}")

    if transcript:
        if len(transcript) > 1600:
            transcript = f"{transcript[:1600].rstrip()}…[truncated]"
        lang_label = caption_lang or "auto"
        parts.append(f"Субтитры ({lang_label}): {transcript}")
    elif parts:
        parts.append(YOUTUBE_NO_CAPTIONS_INSTRUCTION)
    else:
        parts.append(YOUTUBE_NO_METADATA_INSTRUCTION)

    content = "\n".join(parts)
    if len(content) > _MAX_FETCH_CHARS:
        content = f"{content[:_MAX_FETCH_CHARS].rstrip()}…[truncated]"

    return {
        "url": canonical_url,
        "content": content,
    }
