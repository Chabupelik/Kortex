from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from typing import Any
from urllib.parse import urlparse

import httpx
import trafilatura
from ddgs import DDGS

logger = logging.getLogger(__name__)

_TAVILY_ENDPOINT = "https://api.tavily.com/search"
_MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_FETCH_CHARS = 2600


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
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or host.endswith(".local"):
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


class WebIntegration:
    def __init__(self, tavily_api_key: str = "") -> None:
        self._tavily_api_key = tavily_api_key.strip()

    async def search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        cleaned = query.strip()
        if not cleaned:
            return {"status": "error", "error": "Empty search query"}

        limit = max(1, min(max_results, 8))
        if self._tavily_api_key:
            tavily_res = await self._search_tavily(cleaned, limit)
            if tavily_res is not None:
                return tavily_res

        return await self._search_ddgs(cleaned, limit)

    async def _search_tavily(
        self,
        query: str,
        max_results: int,
    ) -> dict[str, Any] | None:
        payload = {
            "api_key": self._tavily_api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": True,
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(_TAVILY_ENDPOINT, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            logger.warning("Tavily search failed, falling back to ddgs", exc_info=True)
            return None

        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": str(item.get("content", ""))[:500],
            }
            for item in data.get("results", [])[:max_results]
        ]
        return {
            "source": "tavily",
            "answer": data.get("answer") or "",
            "results": results,
        }

    async def _search_ddgs(self, query: str, max_results: int) -> dict[str, Any]:
        def _run_ddgs() -> list[dict[str, str]]:
            with DDGS() as ddgs:
                raw = list(ddgs.text(query, max_results=max_results))
            return [
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("href", "")),
                    "content": str(item.get("body", ""))[:500],
                }
                for item in raw
            ]

        results = await asyncio.to_thread(_run_ddgs)
        return {"source": "duckduckgo", "results": results}

    async def fetch_url(self, url: str) -> dict[str, Any]:
        safe_url = await asyncio.to_thread(_validate_public_url, url)

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "KortexBot/1.0"},
        ) as client:
            resp = await client.get(safe_url)
            resp.raise_for_status()

        raw_bytes = resp.content[:_MAX_FETCH_BYTES]
        text_body = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
        content_type = resp.headers.get("content-type", "").lower()

        if "text/plain" in content_type or "application/json" in content_type:
            extracted = text_body.strip()
        else:
            extracted = await asyncio.to_thread(
                lambda: (
                    trafilatura.extract(
                        text_body,
                        include_links=False,
                        include_tables=True,
                    )
                    or ""
                )
            )
            if not extracted:
                extracted = text_body.strip()

        if len(extracted) > _MAX_FETCH_CHARS:
            extracted = f"{extracted[:_MAX_FETCH_CHARS].rstrip()}…[truncated]"

        return {
            "url": str(resp.url),
            "content": extracted,
        }
