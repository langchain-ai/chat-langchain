"""Exclude legal questions before classification and hand them to support."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

import langsmith as ls
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime
from typing_extensions import NotRequired

logger = logging.getLogger(__name__)

_STRONG_LEGAL_PATTERNS = [
    # Data processing agreements
    r"\bdata processing (?:agreement|addendum|terms)s?\b",
    # Cross-border transfer terms
    r"\bstandard contractual clauses?\b",
    # Healthcare
    r"\bbusiness associate (?:agreement|addendum)s?\b",
    r"\bHIPAA\b",
    r"\bprotected health information\b",
    # Contracts
    r"\bmaster (?:services?|subscription) agreements?\b",
    r"\bcontract(?:ual)? (?:amendments?|terms|clauses?|redlines?|renewals?|negotiations?)\b",
    r"\b(?:amend(?:ment|ing)?|redline[sd]?|negotiat\w*|sign\w*) (?:the |our |my |your |a |an |this )?(?:contract|agreement|addendum)s?\b",
    r"\blegal (?:review|terms|team)\b",
    r"\bindemnif\w*\b",
    r"\blimitation of liability\b",
    r"\bliability caps?\b",
]

_AMBIGUOUS_LEGAL_PATTERNS = [
    r"\bDPAs?\b",
    r"\bSCCs?\b",
    r"\bBAAs?\b",
    r"\bMSAs?\b",
    r"\border forms?\b",
    r"\bredlines?\b",
    r"\bhealth (?:data|information|records)\b",
]

_STRONG_LEGAL_RE = re.compile("|".join(_STRONG_LEGAL_PATTERNS), re.IGNORECASE)
_AMBIGUOUS_LEGAL_RE = re.compile("|".join(_AMBIGUOUS_LEGAL_PATTERNS), re.IGNORECASE)
_LEGAL_CONTEXT_RE = re.compile(
    r"\b(?:contracts?|agreements?|addendums?|clauses?|legal|lawyers?|counsel|"
    r"sign(?:ed|ing)?|GDPR|data transfers?|cover(?:s|ed|ing|age)?|compliance|"
    r"customer terms)\b",
    re.IGNORECASE,
)

# Portal chats are not monitored; support only sees a conversation once the
# customer opens a ticket. Never promise a follow-up here, point to the ticket
# path instead: the Contact support button on the portal, or the KB article on
# surfaces without that button (e.g. docs).
SUPPORT_TICKET_ARTICLE_URL = (
    "https://support.langchain.com/articles/"
    "3788815465-how-to-open-support-tickets-via-portal#how-to-submit-a-support-ticket"
)

LEGAL_HANDOFF_MESSAGE = (
    "**I can't answer questions about legal or contract terms, so please open a "
    "support ticket and a person from our team will handle it.**\n\n"
    "That includes DPAs, SCCs, BAAs, HIPAA and health-data coverage, and contract "
    "amendments or redlines. I can't confirm what these documents cover or whether "
    "proposed changes are acceptable, and nothing I've said in this conversation "
    "should be read as legal confirmation.\n\n"
    "If you're on the support portal, click **Contact support** below this reply. "
    "Otherwise, follow the steps in "
    f"[How to Submit a Support Ticket]({SUPPORT_TICKET_ARTICLE_URL})."
)


# Questions about LangChain using customer data for training (Standard Terms
# update announced for Dec 1, moved to Dec 15, 2026). The docs only describe
# Enterprise terms, so models answered "LangChain doesn't train on your data"
# or invented settings paths. Answer these from the public FAQ, deterministically.
# Update TRAINING_OPTOUT_MESSAGE when the opt-out setting ships in LangSmith.
TRAINING_FAQ_URL = (
    "https://support.langchain.com/articles/"
    "1355426865-faqs-tos-privacy-policy-dpa-update-effective-december-1-2026"
)
_TRAIN = r"(?:train(?:s|ed|ing)?(?!\s+(?:mode|loop|set|split|step|epochs?|job|run|pipeline|script|an?|my|our|your)\b)|model[- ]training|improv\w*\s+(?:the\s+|your\s+|its\s+|our\s+)?products?)"
_OPT = r"(?:opt(?:ing|ed|s)?(?:\s+\w+){0,3}?[\s-]*out|disabl\w*|turn(?:ing)?\s+off|exclud\w*|consent)"
_OWN = r"(?:my|our|customer|organi[sz]ation'?s?|company'?s?|team'?s?)\s+(?:data|traces)"
_TRAINING_OPTOUT_RE = re.compile(
    rf"\b{_OPT}\b[^\n?!.。！？]{{0,80}}?\b{_TRAIN}\b|\b{_TRAIN}\b[^\n?!.。！？]{{0,80}}?\b{_OPT}\b"
    r"|\btrain(?:s|ing)?\s+on\s+(?:my|our|your|customer)\s+(?:data|traces)\b"
    rf"|\b{_OWN}\b[^\n?!.。！？]{{0,60}}?\b(?:used|sent|use)\b[^\n?!.。！？]{{0,40}}?\b{_TRAIN}\b"
    r"|\bsection\s+4\.2\b|faqs-tos-privacy-policy-dpa-update"
    r"|\bopt(?:ing)?[\s-]*out\b[^\n?!.。！？]{0,80}?\b(?:terms|tos|privacy\s+policy|december\s+(?:1|15))\b"
    r"|\b(?:terms|tos)\b[^\n?!.。！？]{0,80}?\bopt(?:ing)?[\s-]*out\b",
    re.IGNORECASE,
)
_TRAINING_SUBJECT_RE = re.compile(
    r"\b(?:data|traces?|langsmith|langchain|terms|privacy|section\s+4\.2|organi[sz]ation)\b|faqs-tos"
    # Bare asks like "I want to opt out of model training" name no product, but
    # on this bot "opt out of (the) model training" can only mean LangChain's.
    r"|\bmodel[- ]training\b|\bopt(?:ing)?[\s-]*out\s+(?:of|from)\s+(?:the\s+)?training\b"
    # Noun-first phrasing: "confirm training opt-out", "training opt out".
    r"|\btraining[\s-]+opt(?:ing)?[\s-]*outs?\b",
    re.IGNORECASE,
)


TRAINING_OPTOUT_MESSAGE = (
    "**On LangSmith's self-serve plans (Standard Terms of Service), LangChain may use "
    "your data to train its models and improve the product, and you can opt out at any "
    "time.** Here's what the "
    f"[FAQ on the terms update]({TRAINING_FAQ_URL}) says:\n\n"
    "- **When:** the change takes effect on **December 15, 2026** (it was first "
    "announced for December 1). No data sent before December 15 is used, and none is "
    "used if you've opted out.\n"
    "- **How to opt out:** the opt-out setting isn't in LangSmith settings yet. Until it "
    "is, open a support ticket saying you'd like to opt out, and support will record it "
    "for your organization. Once the setting is available, you can change your choice "
    "there.\n"
    "- **Features:** opting out doesn't turn off any features.\n"
    "- **Enterprise:** if your organization has an enterprise agreement, your terms "
    "haven't changed.\n\n"
    "Check the FAQ for the latest details. To open the ticket: if you're on the support "
    "portal, click **Contact support** below this reply; otherwise follow "
    f"[How to Submit a Support Ticket]({SUPPORT_TICKET_ARTICLE_URL})."
)


def _training_match(text: str) -> re.Match[str] | None:
    """Return a match when the text asks about LangChain training on customer data."""
    match = _TRAINING_OPTOUT_RE.search(text)
    if match and _TRAINING_SUBJECT_RE.search(text):
        return match
    return None


def is_training_optout_question(text: str) -> bool:
    """Return whether the text asks about opting out of training on customer data."""
    return any(kind == "training" for _, kind in _classify_items(text))


class LegalHandoffState(AgentState):
    """Track legal exclusions and handoff delivery for the current turn."""

    legal_handoff: NotRequired[bool]
    legal_handoff_items: NotRequired[list[str]]
    legal_handoff_appended: NotRequired[bool]


def _message_text(content: Any) -> str:
    """Return only the text blocks of a message's content."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = [
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str)
        or (isinstance(block, dict) and block.get("type") == "text")
    ]
    return "\n".join(part for part in parts if isinstance(part, str))


def _legal_match(text: str) -> re.Match[str] | None:
    """Return a strong legal match or an ambiguous match with legal context."""
    match = _STRONG_LEGAL_RE.search(text)
    if match:
        return match
    if _LEGAL_CONTEXT_RE.search(text):
        return _AMBIGUOUS_LEGAL_RE.search(text)
    return None


_REQUEST_BOUNDARY_RE = re.compile(
    r"[?？][\"'”’)]*(?=\s|$)"
    r"|(?<=[.!])(?=\s+(?:(?:also|separately),?\s+"
    r"|how (?:do|can|should) I\b(?!\s+(?:opt[ -]out|do (?:it|this|that))\b)))",
    re.IGNORECASE,
)
_DIRECT_REQUEST_RE = re.compile(
    r"(?<!\s)\s*(?:please|opt|I (?:want|need) to|I'd like to)\b", re.IGNORECASE
)


def _question_items(text: str) -> list[str]:
    """Split listed requests or questions with their preceding context."""
    starts = list(re.finditer(r"(?m)^[ \t]*(?:\d+[.)]|[-*+])\s+", text))
    if starts:
        boundaries = [0] + [match.start() for match in starts[1:]] + [len(text)]
        prefix = text[: starts[0].start()].strip()
        if prefix.endswith(("?", "？")):
            boundaries.insert(1, starts[0].start())
        return [text[a:b].strip() for a, b in zip(boundaries, boundaries[1:])]
    items: list[str] = []
    start = 0
    direct = _DIRECT_REQUEST_RE.match(text, start)
    for end in _REQUEST_BOUNDARY_RE.finditer(text):
        if end[0] or direct:
            items.append(text[start : end.end()].strip())
            start = end.end()
            direct = _DIRECT_REQUEST_RE.match(text, start)
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


_DOCUMENT_RE = re.compile(
    r"^[ \t]*(?P<fence>(?P<marker>[`~])(?P=marker){2,})(?!(?P=marker))[^\n]*(?:\n|$)"
    r"[\s\S]*?(?:^[ \t]*(?P=fence)(?P=marker)*[ \t]*\r?$|\Z)"
    r"|^---[ \t]*\r?\n(?=[ \t]*[\w-]+:)"
    r"[\s\S]*?^---[ \t]*\r?$[\s\S]*",
    re.MULTILINE,
)


def _classify_items(text: str) -> list[tuple[str, str]]:
    """Classify requests separately from pasted document context."""
    items: list[tuple[str, str]] = []
    start = 0
    for document in _DOCUMENT_RE.finditer(text):
        items.extend(
            (item, _request_kind(item))
            for item in _question_items(text[start : document.start()])
        )
        items.append((document[0], "document"))
        start = document.end()
    items.extend((item, _request_kind(item)) for item in _question_items(text[start:]))
    return items


def _request_kind(item: str) -> str:
    """Apply training precedence within each substantive request."""
    if _training_match(item):
        return "training"
    if _legal_match(item):
        return "legal"
    return "other"


def _handoff_identification(items: list[str]) -> str:
    """Identify excluded questions without repeating their legal assertions."""
    labels = []
    for item in items:
        number = re.match(r"\s*(\d+)[.)]", item)
        match = _legal_match(item)
        if match:
            labels.append(
                f"item {number[1]} ({match[0]})"
                if number
                else f"question about {match[0]}"
            )
    return "; ".join(labels)


def is_legal_question(text: str) -> bool:
    """Return whether the text asks about legal or contract terms."""
    return any(kind == "legal" for _, kind in _classify_items(text))


def filter_legal_messages(messages: list) -> list:
    """Return a model-facing view with legal items removed from human messages."""
    filtered = list(messages)
    for index, message in enumerate(messages):
        if not isinstance(message, HumanMessage):
            continue
        text = _message_text(message.content)
        items = _classify_items(text)
        kinds = {kind for _, kind in items} - {"document"}
        if not kinds.intersection({"training", "legal"}):
            continue
        if kinds == {"training"}:
            safe_text = "[Training opt-out question answered from the FAQ.]"
        elif "other" not in kinds:
            safe_text = "[Legal question referred to support.]"
        else:
            safe_text = "\n".join(
                item for item, kind in items if kind in {"other", "document"}
            )
        content: str | list = safe_text
        if isinstance(message.content, list):
            content = [{"type": "text", "text": safe_text}] + [
                block
                for block in message.content
                if isinstance(block, dict) and block.get("type") != "text"
            ]
        filtered[index] = message.model_copy(update={"content": content})
    return filtered


class LegalHandoffMiddleware(AgentMiddleware[LegalHandoffState]):
    """Return a fixed handoff for legal and contract questions."""

    state_schema = LegalHandoffState

    @hook_config(can_jump_to=["end"])
    def before_agent(
        self, state: LegalHandoffState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Exclude restricted requests or end the turn with a fixed response."""
        messages = state.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                text = _message_text(message.content)
                break
        else:
            return None

        items = _classify_items(text)
        kinds = {kind for _, kind in items} - {"document"}
        excluded = [item for item, kind in items if kind == "legal"]
        reset = {
            "legal_handoff": False,
            "legal_handoff_items": [],
            "legal_handoff_appended": False,
        }
        if kinds == {"training"}:
            logger.info("Training opt-out answer triggered")
            self._track_handoff_metadata("training_optout")
            return {
                **reset,
                "messages": [AIMessage(content=TRAINING_OPTOUT_MESSAGE)],
                "legal_handoff": True,
                "jump_to": "end",
            }
        if not excluded:
            return reset if "legal_handoff" in state else None

        match = _legal_match(excluded[0])
        assert match is not None
        term = match.group(0)
        logger.info("Legal handoff triggered by term: %s", term)
        self._track_handoff_metadata(term)
        if "other" not in kinds:
            return {
                **reset,
                "messages": [
                    AIMessage(
                        content=(
                            f"Legal questions identified: {_handoff_identification(excluded)}.\n\n"
                            + LEGAL_HANDOFF_MESSAGE
                        )
                    ),
                ],
                "legal_handoff": True,
                "legal_handoff_items": excluded,
                "jump_to": "end",
            }

        return {
            **reset,
            "legal_handoff_items": excluded,
        }

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(
        self, state: LegalHandoffState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Apply the deterministic legal filter in asynchronous runs."""
        return self.before_agent(state, runtime)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Filter legal items for this model call without editing thread state."""
        return handler(
            request.override(messages=filter_legal_messages(request.messages))
        )

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Filter legal items for this asynchronous model call."""
        return await handler(
            request.override(messages=filter_legal_messages(request.messages))
        )

    def after_agent(
        self, state: LegalHandoffState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Append the fixed handoff once after answering the remaining questions."""
        items = state.get("legal_handoff_items", [])
        if (
            not items
            or state.get("legal_handoff")
            or state.get("legal_handoff_appended")
        ):
            return None
        messages = state.get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage):
            return None
        message = messages[-1]
        if message.tool_calls:
            return None
        paragraph = (
            f"I can't answer the excluded legal questions: {_handoff_identification(items)}. "
            "Please open a support ticket for a person from our team to handle them. "
            "On the support portal, click **Contact support**; otherwise follow "
            f"[How to Submit a Support Ticket]({SUPPORT_TICKET_ARTICLE_URL})."
        )
        content = message.content
        updated = (
            content + "\n\n" + paragraph
            if isinstance(content, str)
            else [*content, {"type": "text", "text": "\n\n" + paragraph}]
        )
        return {
            "messages": [message.model_copy(update={"content": updated})],
            "legal_handoff_appended": True,
        }

    async def aafter_agent(
        self, state: LegalHandoffState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Append the deterministic handoff in asynchronous runs."""
        return self.after_agent(state, runtime)

    def _track_handoff_metadata(self, term: str) -> None:
        """Mark the run so support can find handed-off conversations."""
        try:
            run_tree = ls.get_current_run_tree()
            if run_tree:
                run_tree.metadata["legal_handoff"] = True
                run_tree.metadata["legal_handoff_term"] = term
        except Exception:
            pass


__all__ = [
    "LEGAL_HANDOFF_MESSAGE",
    "TRAINING_FAQ_URL",
    "TRAINING_OPTOUT_MESSAGE",
    "is_training_optout_question",
    "SUPPORT_TICKET_ARTICLE_URL",
    "LegalHandoffMiddleware",
    "filter_legal_messages",
    "is_legal_question",
]
