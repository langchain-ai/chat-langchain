"""Validate final-answer links without an additional model turn."""

import asyncio
import logging
import re
from typing import Any

import httpx
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from src.tools.anchor_tools import resolve_fragments
from src.tools.link_check_tools import (
    MAX_REDIRECTS,
    USER_AGENT,
    _assert_public_destination,
    _canonicalize_docs_url,
    _check_urls_async,
)

logger = logging.getLogger(__name__)
VALIDATION_BUDGET = 5.0
# Anchor repair is optional: it never holds up link validation past this.
ANCHOR_BUDGET = 2.0
# One character per repetition: a nested `+` here backtracks exponentially when a
# markdown link is not closed by a recognized delimiter.
_URL = r"https?://(?:[^\s<>`\[\]()）]|\([^\s<>`\[\]()）]*\))+"
_MARKDOWN_URL = r"[A-Za-z][A-Za-z0-9+.-]*:(?:[^\s<>`\[\]()）]|\([^\s<>`\[\]()）]*\))*"
_LINK = re.compile(
    rf'\[(?P<label>[^\]\n]{{0,1000}})\]\(<?(?P<markdown>{_MARKDOWN_URL})>?(?:\s+"[^"\n]*")?[)）]'
    rf"|<(?P<auto>{_URL})>|(?P<bare>{_URL})"
)
_CODE = re.compile(
    r"^[ \t]{0,3}(?P<fence>(?P<marker>`|~)(?P=marker){2,})[^\n]*\n.*?"
    r"(?:^[ \t]{0,3}(?P=fence)(?P=marker)*[ \t]*\r?(?:\n|$)|\Z)"
    r"|(?<!`)(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)",
    re.MULTILINE | re.DOTALL,
)
_CODE_OR_LINK = re.compile(rf"(?:{_CODE.pattern})|(?:{_LINK.pattern})", _CODE.flags)
_DOCS_HEADING = re.compile(
    r"^[ \t]*(?:\*\*Relevant docs:?\*\*:?|Relevant docs:?)"
    r"[ \t]*\r?(?:\n|$)",
    re.IGNORECASE | re.MULTILINE,
)
_LIST_ITEM = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+(.*?)\s*$")


def _url(match: re.Match) -> str:
    """Extract a link destination without prose punctuation."""
    return match["markdown"] or match["auto"] or match["bare"].rstrip(".,;:!?\"'}")


def _segments(text: str) -> list[tuple[bool, str]]:
    """Split prose and verbatim code while keeping markdown links intact."""
    segments = []
    start = 0
    for match in _CODE_OR_LINK.finditer(text):
        if not (match["fence"] or match["ticks"]):
            continue
        segments.append((False, text[start : match.start()]))
        segments.append((True, match[0]))
        start = match.end()
    segments.append((False, text[start:]))
    return segments


def _canonicalize_links(text: str) -> str:
    """Rewrite prose destinations while preserving labels, punctuation, and code."""

    def replace(match: re.Match) -> str:
        url = _url(match)
        if url.split(":", 1)[0].lower() not in {"http", "https"}:
            return match[0]
        group = "markdown" if match["markdown"] else "auto" if match["auto"] else "bare"
        start = match.start(group) - match.start()
        suffix = match[0][start + len(url) :]
        if match["markdown"] and suffix.endswith("）"):
            suffix = suffix[:-1] + ")"
        return match[0][:start] + _canonicalize_docs_url(url) + suffix

    return "".join(
        segment if code else _LINK.sub(replace, segment)
        for code, segment in _segments(text)
    )


def _replace_urls(text: str, fixes: dict[str, str]) -> str:
    """Swap repaired destinations into prose links, leaving code untouched."""

    def replace(match: re.Match) -> str:
        url = _url(match)
        if url not in fixes:
            return match[0]
        group = "markdown" if match["markdown"] else "auto" if match["auto"] else "bare"
        start = match.start(group) - match.start()
        return match[0][:start] + fixes[url] + match[0][start + len(url) :]

    return "".join(
        segment if code else _LINK.sub(replace, segment)
        for code, segment in _segments(text)
    )


async def _resolve_fragments(urls: list[str], timeout: float) -> dict[str, str]:
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        max_redirects=MAX_REDIRECTS,
        event_hooks={"request": [_assert_public_destination]},
    ) as client:
        return await resolve_fragments(client, urls, timeout)


def _remove_invalid(text: str, invalid: set[str]) -> str:
    """Remove rejected prose links while preserving code verbatim."""
    rewritten = "".join(
        segment if code else _remove_invalid_prose(segment, invalid)
        for code, segment in _segments(text)
    )
    return _remove_empty_docs_heading(rewritten)


def _remove_empty_docs_heading(text: str) -> str:
    """Remove empty documentation headings without altering code segments."""
    masked = "".join(
        re.sub(r"[^\r\n]", "x", segment) if code else segment
        for code, segment in _segments(text)
    )
    for heading in reversed(list(_DOCS_HEADING.finditer(masked))):
        following = masked[heading.end() :].splitlines()
        if (
            len(following) > 1
            and not following[0].strip()
            and _LIST_ITEM.fullmatch(following[1])
        ):
            following.pop(0)
        items = []
        for line in following:
            if not line.strip():
                break
            items.append(line)
        if not any(_LIST_ITEM.fullmatch(line) for line in items):
            text = text[: heading.start()] + text[heading.end() :]
    segments = _segments(text)
    code, last = segments[-1]
    if not code:
        segments[-1] = (False, last.rstrip())
    return "".join(segment for _, segment in segments)


def _remove_invalid_prose(text: str, invalid: set[str]) -> str:
    """Remove rejected destinations while keeping descriptive prose."""
    lines = []
    for line in text.splitlines(keepends=True):
        item = _LIST_ITEM.fullmatch(line.rstrip("\r\n"))
        link = _LINK.fullmatch(item[1]) if item else None
        if (
            link
            and _url(link) in invalid
            and _url(link).split(":", 1)[0].lower() in {"http", "https"}
            and (not link["bare"] or link[0] == _url(link))
        ):
            continue

        def replace(match: re.Match) -> str:
            if _url(match) not in invalid:
                return match[0]
            if match["markdown"]:
                return match["label"]
            if match["bare"]:
                return match[0][len(_url(match)) :]
            return ""

        lines.append(_LINK.sub(replace, line))
    return "".join(lines)


class LinkValidationMiddleware(AgentMiddleware):
    """Check URLs in the final model message with a fail-open budget."""

    async def aafter_model(
        self, state: AgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Replace invalid final-answer links in the existing message."""
        messages = state.get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage):
            return None
        message = messages[-1]
        if message.tool_calls:
            return None
        content = message.content
        blocks = [content] if isinstance(content, str) else content
        texts = [
            block if isinstance(block, str) else block["text"]
            for block in blocks
            if isinstance(block, str)
            or (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        ]
        canonical_texts = [_canonicalize_links(text) for text in texts]
        urls = list(
            dict.fromkeys(
                _url(m)
                for text in canonical_texts
                for code, segment in _segments(text)
                if not code
                for m in _LINK.finditer(segment)
            )
        )
        invalid = {
            url
            for url in urls
            if url.split(":", 1)[0].lower() not in {"http", "https", "mailto"}
        }
        urls = [
            url for url in urls if url.split(":", 1)[0].lower() in {"http", "https"}
        ]
        if not urls and not invalid:
            return None
        fixes: dict[str, str] = {}
        try:
            if urls:
                checked, anchors = await asyncio.wait_for(
                    asyncio.gather(
                        _check_urls_async(urls, VALIDATION_BUDGET),
                        asyncio.wait_for(
                            _resolve_fragments(urls, ANCHOR_BUDGET), ANCHOR_BUDGET
                        ),
                        return_exceptions=True,
                    ),
                    timeout=VALIDATION_BUDGET,
                )
                if isinstance(checked, BaseException):
                    raise checked
                invalid.update(
                    result.url
                    for result in checked
                    if not result.valid and not result.operational_failure
                )
                if isinstance(anchors, dict):
                    fixes = {k: v for k, v in anchors.items() if k not in invalid}
        except Exception:
            logger.warning(
                "Final-answer link validation failed; preserving unchecked links",
                exc_info=True,
            )
        if not invalid and not fixes and canonical_texts == texts:
            return None

        def rewrite(text: str) -> str:
            canonical = _canonicalize_links(text)
            if invalid:
                canonical = _remove_invalid(canonical, invalid)
            return _replace_urls(canonical, fixes) if fixes else canonical

        updated: str | list[str | dict]
        if isinstance(content, str):
            updated = rewrite(content)
        else:
            updated = [
                rewrite(block)
                if isinstance(block, str)
                else {**block, "text": rewrite(block["text"])}
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                else block
                for block in content
            ]
        return {"messages": [message.model_copy(update={"content": updated})]}
