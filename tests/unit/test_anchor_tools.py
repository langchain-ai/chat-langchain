"""Tests for snapping docs section anchors to ids the page renders."""

import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage

from src.middleware.link_validation_middleware import LinkValidationMiddleware
from src.tools import anchor_tools
from src.tools.anchor_tools import _snap, resolve_fragments
from src.tools.link_check_tools import LinkCheckResult

IDS = frozenset(
    {
        "copy-code-button",
        "step-3-create-a-search-tool",
        "step-4-create-a-deep-agent",
        "ai-message",
        "custom-pii-types",
        "use-@traceable-/-traceable",
        "built-in-read_file-tool",
        "async-with-python-<-3-11",
        "do-i-need-to-use-langchain-to-use-langgraph-what\u2019s-the-difference",
        "tool-return-values",
        "summarize-messages",
        "trim-messages",
        "delete-messages",
    }
)


@pytest.mark.parametrize(
    "fragment,expected",
    [
        ("create-a-deep-agent", "step-4-create-a-deep-agent"),
        ("ai-message-5", "ai-message"),
        ("custom-pii-types-7", "custom-pii-types"),
        ("use-traceable--traceable", "use-@traceable-/-traceable"),
        ("built-in-read-file-tool", "built-in-read_file-tool"),
        ("async-with-python-311", "async-with-python-<-3-11"),
        (
            "do-i-need-to-use-langchain-to-use-langgraph-whats-the-difference",
            "do-i-need-to-use-langchain-to-use-langgraph-what\u2019s-the-difference",
        ),
        ("return-values", "tool-return-values"),
    ],
)
def test_snaps_near_miss_to_single_id(fragment, expected):
    assert _snap(fragment, IDS) == expected


@pytest.mark.parametrize(
    "fragment",
    [
        "ai-message",  # already valid
        "summary",  # no id normalizes to it: guessing would mislead
        "messages",  # several ids contain it: ambiguous
        "stop-and-wake",
        "",
    ],
)
def test_leaves_valid_unknown_and_ambiguous_fragments(fragment):
    assert _snap(fragment, IDS) is None


def test_snap_is_fast_on_adversarial_fragments():
    ids = frozenset(f"section-{i}-" + "a-" * 50 for i in range(300))
    start = time.perf_counter()
    _snap("-" * 50_000 + "a" * 50_000, ids)
    _snap("a-" * 25_000, ids)
    assert time.perf_counter() - start < 1.0


def _client(body: str, status: int = 200) -> httpx.AsyncClient:
    def handler(request):
        return httpx.Response(status, text=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_resolve_fragments_reads_page_ids_once_and_encodes():
    anchor_tools._page_ids.clear()
    page = "https://docs.langchain.com/oss/python/langsmith/annotate"
    body = '<h2 id="use-@traceable-/-traceable">x</h2><h2 id="why-join-&amp;-rejoin">y</h2>'
    urls = [
        f"{page}#use-traceable--traceable",
        f"{page}#why-join-&-rejoin",  # valid once entities are decoded
        f"{page}#nothing-like-it",
        "https://example.com/page#use-traceable--traceable",
        f"{page}",
    ]
    async with _client(body) as client:
        fixes = await resolve_fragments(client, urls, 1.0)
    assert fixes == {urls[0]: f"{page}#use-@traceable-/-traceable"}


@pytest.mark.asyncio
async def test_resolve_fragments_fails_open_on_errors():
    anchor_tools._page_ids.clear()
    url = "https://docs.langchain.com/missing#create-a-deep-agent"
    async with _client("not found", 404) as client:
        assert await resolve_fragments(client, [url], 1.0) == {}


@pytest.mark.asyncio
async def test_middleware_swaps_repaired_anchor_in_prose_not_code():
    old = "https://docs.langchain.com/oss/python/deepagents/quickstart#create-a-deep-agent"
    new = "https://docs.langchain.com/oss/python/deepagents/quickstart#step-4-create-a-deep-agent"
    text = f"See [quickstart]({old}) and <{old}>.\n\n```\n{old}\n```\n"
    message = AIMessage(content=text, id="answer")
    with (
        patch(
            "src.middleware.link_validation_middleware._check_urls_async",
            AsyncMock(return_value=[LinkCheckResult(old, True, 200)]),
        ),
        patch(
            "src.middleware.link_validation_middleware._resolve_fragments",
            AsyncMock(return_value={old: new}),
        ),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    content = result["messages"][0].content
    assert content == f"See [quickstart]({new}) and <{new}>.\n\n```\n{old}\n```\n"


@pytest.mark.asyncio
async def test_middleware_ignores_anchor_errors():
    url = "https://docs.langchain.com/oss/python/x#y"
    message = AIMessage(content=f"See [x]({url}).", id="answer")
    with (
        patch(
            "src.middleware.link_validation_middleware._check_urls_async",
            AsyncMock(return_value=[LinkCheckResult(url, True, 200)]),
        ),
        patch(
            "src.middleware.link_validation_middleware._resolve_fragments",
            AsyncMock(side_effect=RuntimeError("boom")),
        ),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    assert result is None


@pytest.mark.asyncio
async def test_slow_anchor_lookup_does_not_block_link_removal():
    import asyncio

    bad = "https://docs.langchain.com/missing"
    message = AIMessage(content=f"See [x]({bad}).", id="answer")

    async def slow(*_):
        await asyncio.sleep(10)

    with (
        patch(
            "src.middleware.link_validation_middleware._check_urls_async",
            AsyncMock(return_value=[LinkCheckResult(bad, False, 404)]),
        ),
        patch("src.middleware.link_validation_middleware._resolve_fragments", slow),
        patch("src.middleware.link_validation_middleware.ANCHOR_BUDGET", 0.01),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    assert result["messages"][0].content == "See x."
