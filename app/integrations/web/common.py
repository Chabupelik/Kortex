from __future__ import annotations

import html
import ipaddress
import re
import socket
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
}

_MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_FETCH_CHARS = 2600

_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_REL_AGE_RE = re.compile(r"^(\d+)\s*(m|min|h|hr|hrs|d|w|м|мин|ч|д)\b", re.IGNORECASE)


def _is_forbidden_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    cleaned_url = url.strip().strip("<>\"'»«")
    parsed = urlparse(cleaned_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only http/https URLs with a valid hostname are allowed")

    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or host.endswith(".local"):  # noqa: S104
        raise ValueError("Access to local/internal hosts is forbidden")

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_forbidden_ip(str(literal_ip)):
            raise ValueError("Access to private IP addresses is forbidden")
        return parsed.geturl()

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as dns_err:
        raise ValueError(f"Cannot resolve hostname: {host}") from dns_err
    for info in infos:
        resolved_ip = str(info[4][0])
        if _is_forbidden_ip(resolved_ip):
            raise ValueError("Resolved IP address is private or forbidden")

    return parsed.geturl()


def _clean_plain_text(raw: str | None) -> str:
    if not raw:
        return ""
    stripped = _HTML_TAG_RE.sub(" ", html.unescape(raw))
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _parse_published_at(
    raw: str | None,
    *,
    now: datetime | None = None,
) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    rel = _REL_AGE_RE.match(text)
    if rel:
        amount = int(rel.group(1))
        unit = rel.group(2).lower()
        ref = (now or datetime.now(UTC)).astimezone(UTC)
        if unit in {"m", "min", "м", "мин"}:
            return ref - timedelta(minutes=amount)
        if unit in {"h", "hr", "hrs", "ч"}:
            return ref - timedelta(hours=amount)
        if unit in {"d", "д"}:
            return ref - timedelta(days=amount)
        if unit == "w":
            return ref - timedelta(weeks=amount)

    iso_candidate = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(text)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except (TypeError, ValueError):
        return None


def _detect_region(query: str) -> str:
    return "ru-ru" if _CYRILLIC_RE.search(query) else "wt-wt"


def _freshness_to_timelimit(freshness: str | None) -> str | None:
    mapping = {"day": "d", "week": "w", "month": "m"}
    return mapping.get(freshness or "")


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-zа-яё0-9]+", "", title.lower())[:48]


def _sort_and_format_results(
    items: list[dict[str, Any]],
    limit: int,
    *,
    preserve_order: bool = False,
    dedup_by_title: bool = False,
) -> list[dict[str, Any]]:
    def _sort_key(item: dict[str, Any]) -> float:
        ts = item.get("_ts")
        return ts.timestamp() if isinstance(ts, datetime) else 0.0

    ordered = items if preserve_order else sorted(items, key=_sort_key, reverse=True)
    cleaned: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for item in ordered:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        title_key = _normalize_title_key(title)
        dedup_key = (title_key or url) if dedup_by_title else (url or title_key)
        if dedup_key and dedup_key in seen_keys:
            continue
        if dedup_key:
            seen_keys.add(dedup_key)
        copy = {k: v for k, v in item.items() if k != "_ts"}
        cleaned.append(copy)
        if len(cleaned) >= limit:
            break
    return cleaned
