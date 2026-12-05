"""Repair section anchors in docs.langchain.com links.

Models often write a fragment that is close to, but not, the id the docs site renders
(a dedupe suffix like ``#ai-message-5``, a missing ``step-4-`` prefix, or punctuation
dropped from ``#use-@traceable-/-traceable``). The page loads but stays at the top. This
module reads the page's ids and snaps such a fragment to the one id it normalizes to.
Fragments that already exist, or that match no id (or several), are left unchanged.
"""

import asyncio
import html
import logging
import re
import time
from urllib.parse import quote, unquote, urlparse, urlunparse

import httpx

logger = logging.getLogger(__name__)

DOCS_HOST = "docs.langchain.com"
MAX_PAGE_BYTES = 4_000_000
CACHE_TTL = 3600.0
CACHE_MAX = 512
_ID = re.compile(r'\bid="([^"<>\n]{1,300})"')
_FRAGMENT_SAFE = "-_.~!$&'*+,;=:@/"
_page_ids: dict[str, tuple[float, frozenset[str]]] = {}


def _normalize(fragment: str) -> str:
    """Compare ids by words only: no step prefix, dedupe suffix, or punctuation."""
    value = html.unescape(fragment).lower().replace("\u2019", "").replace("'", "")
    value = re.sub(r"^step-\d{1,3}-", "", value)
    value = re.sub(r"-\d{1,3}$", "", value)
    return "-".join(word for word in re.split(r"[^a-z0-9]+", value) if word)


def _page_url(url: str) -> str | None:
    """Return the page a docs.langchain.com fragment link points at, else None."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != DOCS_HOST or not parsed.fragment:
        return None
    return urlunparse(parsed._replace(fragment=""))


def _snap(fragment: str, ids: frozenset[str]) -> str | None:
    """Return the single id a missing fragment stands for, or None to leave it."""
    if fragment in ids:
        return None
    target = _normalize(fragment)
    if not target:
        return None
    candidates = [i for i in ids if _normalize(i) == target]
    if not candidates and target.count("-") >= 1:
        padded = f"-{target}-"
        candidates = [i for i in ids if padded in f"-{_normalize(i)}-"]
    candidates = sorted(set(candidates))
    if len(candidates) != 1 or candidates[0] == fragment:
        return None
    return candidates[0]


async def _fetch_ids(
    client: httpx.AsyncClient, page: str, timeout: float
) -> frozenset[str] | None:
    cached = _page_ids.get(page)
    if cached and time.monotonic() - cached[0] < CACHE_TTL:
        return cached[1]
    try:
        async with client.stream(
            "GET", page, timeout=timeout, follow_redirects=True
        ) as response:
            if response.status_code != 200 or response.url.host != DOCS_HOST:
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > MAX_PAGE_BYTES:
                    return None
    except Exception:
        logger.debug("Could not read anchors for %s", page, exc_info=True)
        return None
    ids = frozenset(
        html.unescape(i)
        for i in _ID.findall(body.decode("utf-8", "replace"))
        if not i.startswith(("radix", ":", "/"))
    )
    if len(_page_ids) >= CACHE_MAX:
        _page_ids.pop(next(iter(_page_ids)))
    _page_ids[page] = (time.monotonic(), ids)
    return ids


async def resolve_fragments(
    client: httpx.AsyncClient, urls: list[str], timeout: float
) -> dict[str, str]:
    """Map each docs link whose fragment is missing to a link with the real id."""
    pages: dict[str, list[str]] = {}
    for url in urls:
        page = _page_url(url)
        if page:
            pages.setdefault(page, []).append(url)
    if not pages:
        return {}
    found = await asyncio.gather(*(_fetch_ids(client, p, timeout) for p in pages))
    fixes = {}
    for (page, links), ids in zip(pages.items(), found):
        if not ids:
            continue
        for url in links:
            parsed = urlparse(url)
            snapped = _snap(unquote(parsed.fragment), ids)
            if snapped:
                fixes[url] = urlunparse(
                    parsed._replace(fragment=quote(snapped, safe=_FRAGMENT_SAFE))
                )
    return fixes
