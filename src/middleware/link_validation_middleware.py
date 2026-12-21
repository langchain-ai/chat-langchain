"""Validate final-answer links and model IDs without an additional model turn."""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from src.middleware.search_result_trim_middleware import _is_docs_search
from src.middleware.tool_retry_middleware import FILESYSTEM_TOOL
from src.tools.anchor_tools import resolve_fragments
from src.tools.link_check_tools import (
    _canonicalize_docs_url,
    _check_urls_async,
    _public_link_client,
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

_MODEL_FAMILIES = {
    "openai": r"(?:(?:chat)?gpt-[0-9][a-z0-9]*|o[1-9][0-9]*)",
    "anthropic": r"claude-(?:[0-9]|(?:opus|sonnet|haiku)-[0-9])[a-z0-9]*",
    "google_genai": r"gemini-[0-9][a-z0-9]*",
    "meta": r"(?:llama-?[0-9][a-z0-9]*|llama-guard-[0-9]+)",
    "mistralai": r"(?:mistral-(?:tiny|small|medium|large|nemo|saba|embed|[0-9][a-z0-9]*)|mixtral-[0-9][a-z0-9]*|ministral-[0-9][a-z0-9]*|codestral)",
}
_MODEL_SUFFIX = r"(?:[-.][a-z0-9]+)*(?::[a-z0-9]+(?:[._-][a-z0-9]+)*)?"
_MODEL_ID = re.compile(
    rf"{_URL}|(?<![\w./:-])(?:(?P<provider>[a-z][a-z0-9_-]*)[:/])?"
    rf"(?P<model>{'|'.join(f'(?P<{provider}>{pattern}{_MODEL_SUFFIX})' for provider, pattern in _MODEL_FAMILIES.items())})"
    r"(?![\w/-]|[.:][\w-])",
    re.IGNORECASE,
)
_MODEL_PROVIDER_ALIASES = {
    "google": "google_genai",
    "meta-llama": "meta",
    "mistral": "mistralai",
}
_MODEL_PLACEHOLDER = "<model-id-from-docs>"
_MODEL_NOTE = (
    "Replace `<model-id-from-docs>` with a model ID documented for your use case."
)
_MODEL_CALL = re.compile(
    r'^(?:\w+\s*=\s*)?(?:\w+\.)*\w+\([^\n]*?\bmodel\s*=\s*(["\'])$'
)


def _model_provider(match: re.Match[str]) -> str:
    """Resolve an explicit provider or the provider associated with the family."""
    if provider := match["provider"]:
        provider = provider.lower()
        return _MODEL_PROVIDER_ALIASES.get(provider, provider)
    return next(provider for provider in _MODEL_FAMILIES if match[provider])


def _model_call_key(line: str, match: re.Match[str]) -> tuple[str, str, str] | None:
    """Match documented calls with the same provider and surrounding arguments."""
    before = line[: match.start()].strip()
    after = line[match.end() :].strip()
    if (call := _MODEL_CALL.fullmatch(before)) and after.startswith(call[1]):
        if after.endswith(")") and not any(
            m["model"] for m in _MODEL_ID.finditer(after)
        ):
            return _model_provider(match), before, after
    return None


def _ground_model_ids(texts: list[str], messages: list[AnyMessage]) -> list[str]:
    """Keep grounded identifiers and replace unsupported identifiers in answer text."""
    if not any(m["model"] for text in texts for m in _MODEL_ID.finditer(text)):
        return texts

    supported: dict[str, set[str]] = {}
    examples: dict[tuple[str, str, str], set[str]] = {}
    for message in messages:
        text = message.text
        is_page = isinstance(message, ToolMessage) and (
            message.name == FILESYSTEM_TOOL
            or (
                message.name == "read_integration_page"
                and text.startswith("Page: https://docs.langchain.com/")
            )
        )
        if not isinstance(message, HumanMessage) and not (
            isinstance(message, ToolMessage)
            and message.status == "success"
            and (is_page or _is_docs_search(message.name or ""))
        ):
            continue
        for match in _MODEL_ID.finditer(text):
            if match["model"]:
                supported.setdefault(match["model"], set()).add(_model_provider(match))
        if is_page:
            for fence in _CODE.finditer(text):
                if not fence["fence"]:
                    continue
                for line in fence[0].splitlines():
                    for match in _MODEL_ID.finditer(line):
                        if match["model"] and (key := _model_call_key(line, match)):
                            examples.setdefault(key, set()).add(match[0])

    needs_placeholder = False
    replacements = 0

    def rewrite(line: str) -> str:
        def replace(match: re.Match[str]) -> str:
            nonlocal needs_placeholder, replacements
            if not match["model"]:
                return match[0]
            providers = supported.get(match["model"], set())
            if providers and (
                not match["provider"] or _model_provider(match) in providers
            ):
                return match[0]
            replacements += 1
            key = _model_call_key(line, match)
            candidates = examples.get(key, set()) if key else set()
            if len(candidates) == 1:
                return next(iter(candidates))
            needs_placeholder = True
            return _MODEL_PLACEHOLDER

        return _MODEL_ID.sub(replace, line)

    updated = ["".join(map(rewrite, text.splitlines(keepends=True))) for text in texts]
    if needs_placeholder:
        updated[-1] += "\n\n" + _MODEL_NOTE
    if replacements:
        logger.info("Replaced %d unsupported final-answer model IDs", replacements)
    return updated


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


_TRANSLATE = re.compile(
    r"\b(?:translat(?:e|ion)|traduc\w*|traduz\w*|tradui\w*|übersetz\w*)\b|翻[译譯]|翻訳|번역",
    re.IGNORECASE,
)
_PAGE = re.compile(
    r"\b(?:page|página|seite|docs|documentation)\b|页[面網]?|頁|文档|ページ|페이지",
    re.IGNORECASE,
)
_PARTIAL = re.compile(
    r"\b(?:this|that|the|first|next|last|only|one)\s+(?:section|paragraph|excerpt|snippet|sentence)\b"
    r"|\b(?:esta|este|la|el|solo)\s+(?:sección|párrafo)\b"
    r"|\b(?:cet|ce|un)\s+extrait\b|\bdiesen\s+abschnitt\b"
    r"|这一段|這一段|只翻[译譯]|段落|片段",
    re.IGNORECASE,
)
_CONTINUE = re.compile(
    r"(?:please\s+)?(?:continue|keep going|next section|continúa|continuez|继续|繼續|下一节|下一節|続けて|계속)[.!。！]?",
    re.IGNORECASE,
)
_TAG = re.compile(
    r"(?<!\\)<(?P<closing>/)?(?P<name>[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*)(?=[\s/>])"
    r"""(?P<attrs>(?:[^<>"']|"[^"]*"|'[^']*'){0,1000})>"""
)
_CODE_OR_TAG = re.compile(rf"(?:{_CODE.pattern})|(?:{_TAG.pattern})", _CODE.flags)
_ATTR = re.compile(
    r"""(?:^|\s)(title|href|tip|content|cta|description)\s*=\s*(?:"([^"]*)"|'([^']*)')"""
)
_CALLOUTS = ("Tip", "Note", "Info", "Warning", "Callout")
_LABELS = {
    "es": ("Consejo", "Nota", "Información", "Advertencia", "Aviso"),
    "zh": ("提示", "注意", "信息", "警告", "提醒"),
    "ja": ("ヒント", "注記", "情報", "警告", "補足"),
    "ko": ("팁", "참고", "정보", "경고", "안내"),
    "fr": ("Conseil", "Note", "Information", "Avertissement", "Remarque"),
    "pt": ("Dica", "Nota", "Informação", "Aviso", "Atenção"),
    "de": ("Tipp", "Hinweis", "Information", "Warnung", "Anmerkung"),
}
_TARGET_LANGUAGE = re.compile(
    r"(?:\b(?:to|into|in|al|en|para|auf)\s+)"
    r"(spanish|español|chinese|japanese|korean|french|français|portuguese|português|german|deutsch|english)\b"
    r"|(?:成|為|为)(中文|英文|日文|韩文)",
    re.IGNORECASE,
)
_LANGUAGE_CODES = {
    "spanish": "es",
    "español": "es",
    "chinese": "zh",
    "中文": "zh",
    "japanese": "ja",
    "日文": "ja",
    "korean": "ko",
    "韩文": "ko",
    "french": "fr",
    "français": "fr",
    "portuguese": "pt",
    "português": "pt",
    "german": "de",
    "deutsch": "de",
    "english": "en",
    "英文": "en",
}


def _has_docs_url(text: str, hosts: set[str]) -> bool:
    for match in re.finditer(_URL, text, re.IGNORECASE):
        try:
            url = urlparse(match[0])
            if url.scheme == "https" and url.hostname in hosts:
                return True
        except ValueError:
            continue
    return False


def _translation_request(messages: list[AnyMessage]) -> str | None:
    read_docs = False
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == FILESYSTEM_TOOL:
            read_docs = True
        if not isinstance(message, HumanMessage):
            continue
        request, *context = re.split(
            r"\s---\s|Context about the user's current page:", message.text, maxsplit=1
        )
        request = request.strip()
        if _CONTINUE.fullmatch(request):
            continue
        docs_embed = bool(
            context
            and _has_docs_url(
                context[0], {"docs.langchain.com", "reference.langchain.com"}
            )
        )
        if (
            _TRANSLATE.search(request)
            and (
                docs_embed
                or (
                    _PAGE.search(request)
                    and (read_docs or _has_docs_url(request, {"docs.langchain.com"}))
                )
            )
            and not _PARTIAL.search(request)
        ):
            return request
        return None
    return None


def _callout_labels(request: str) -> dict[str, str]:
    target = _TARGET_LANGUAGE.search(request)
    if target:
        language = _LANGUAGE_CODES[(target[1] or target[2]).lower()]
    else:
        language = next(
            (
                code
                for code, pattern in (
                    ("ja", r"[\u3040-\u30ff]"),
                    ("ko", r"[\uac00-\ud7af]"),
                    ("zh", r"[\u4e00-\u9fff]"),
                    ("fr", r"\btradui"),
                    ("pt", r"\btraduz"),
                    ("de", r"\bübersetz"),
                    ("es", r"\btraduc"),
                )
                if re.search(pattern, request, re.IGNORECASE)
            ),
            "en",
        )
    return dict(zip(_CALLOUTS, _LABELS.get(language, _CALLOUTS), strict=True))


@dataclass
class _Component:
    name: str
    attrs: dict[str, str] = field(default_factory=dict)
    parts: list[str] = field(default_factory=list)
    step: int = 0


def _prefix_lines(text: str, prefix: str) -> str:
    return "\n".join(
        prefix + line if line else prefix.rstrip()
        for line in text.strip("\n").splitlines()
    )


def _format_body(body: str, prefix: str) -> str:
    chunks = []
    prose: list[str] = []
    for code, segment in _segments(body):
        match = _CODE.match(segment) if code else None
        if match and match["fence"]:
            chunks.append(_prefix_lines("".join(prose), prefix))
            chunks.append("\n\n" + segment + "\n")
            prose.clear()
        else:
            prose.append(segment)
    chunks.append(_prefix_lines("".join(prose), prefix))
    return "".join(chunks)


def _render_component(
    component: _Component, parent: _Component, labels: dict[str, str]
) -> str:
    name, attrs = component.name, component.attrs
    body = "".join(component.parts)
    title = attrs.get("title", "")
    if name in labels:
        label = title or labels[name]
        return f"\n\n> **{label}:**\n{_format_body(body, '> ')}\n\n"
    if name == "Tooltip":
        tip = attrs.get("tip") or attrs.get("content")
        href = attrs.get("href")
        if href:
            tip = f"[{tip or attrs.get('cta') or href}](<{href}>)"
        return f"{body} ({tip})" if tip else body
    if name == "Card" and attrs.get("href"):
        href = attrs["href"]
        title = (title or href).replace("[", r"\[").replace("]", r"\]")
        description = attrs.get("description")
        if description:
            body = f"{description}\n\n{body}"
        return f"\n\n- [{title}](<{href}>)\n\n{_format_body(body, '  ')}\n\n"
    if name == "Step":
        parent.step += 1
        marker = f"{parent.step}. "
        return f"\n\n{marker}**{title}**\n\n{_format_body(body, ' ' * len(marker))}\n\n"
    if title:
        return f"\n\n**{title}**\n\n{body}\n\n"
    return body


def _render_translation(text: str, labels: dict[str, str]) -> str:
    stack = [_Component("")]
    start = 0
    for token in _CODE_OR_TAG.finditer(text):
        stack[-1].parts.append(text[start : token.start()])
        start = token.end()
        name = token["name"]
        if not name:
            stack[-1].parts.append(token[0])
        elif token["closing"]:
            if stack[-1].name == name:
                component = stack.pop()
                stack[-1].parts.append(_render_component(component, stack[-1], labels))
        else:
            attrs = {
                match[1]: match[2] if match[2] is not None else match[3]
                for match in _ATTR.finditer(token["attrs"])
            }
            component = _Component(name, attrs)
            if not token["attrs"].rstrip().endswith("/"):
                stack.append(component)
            elif name != "Icon":
                stack[-1].parts.append(_render_component(component, stack[-1], labels))
    stack[-1].parts.append(text[start:])
    while len(stack) > 1:
        component = stack.pop()
        stack[-1].parts.append(_render_component(component, stack[-1], labels))
    return "".join(stack[0].parts)


async def _resolve_fragments(urls: list[str], timeout: float) -> dict[str, str]:
    async with _public_link_client() as client:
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
    """Check links and model IDs in the final model message."""

    async def aafter_model(
        self, state: AgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Format translations and validate final-answer links and model IDs."""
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
        request = _translation_request(messages)
        labels = _callout_labels(request) if request else None

        def prepare(text: str) -> str:
            if labels is not None:
                text = _render_translation(text, labels)
            return _canonicalize_links(text)

        canonical_texts = _ground_model_ids(
            [prepare(text) for text in texts], messages[:-1]
        )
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
        if not urls and not invalid and canonical_texts == texts:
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

        def rewrite(canonical: str) -> str:
            if invalid:
                canonical = _remove_invalid(canonical, invalid)
            return _replace_urls(canonical, fixes) if fixes else canonical

        updated: str | list[str | dict]
        if isinstance(content, str):
            updated = rewrite(canonical_texts[0])
        else:
            prepared = iter(canonical_texts)
            updated = [
                rewrite(next(prepared))
                if isinstance(block, str)
                else {**block, "text": rewrite(next(prepared))}
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                else block
                for block in content
            ]
        return {"messages": [message.model_copy(update={"content": updated})]}
