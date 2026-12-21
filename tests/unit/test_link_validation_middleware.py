"""Tests for deterministic final-answer link validation."""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.message import add_messages

from src.middleware.link_validation_middleware import LinkValidationMiddleware
from src.tools.link_check_tools import LinkCheckResult, _check_single_url

GOOD = "https://docs.langchain.com/valid"
BAD = "https://docs.langchain.com/missing#details"
TARGET = "src.middleware.link_validation_middleware._check_urls_async"


@pytest.fixture(autouse=True)
def no_anchor_fetch():
    """Anchor repair reads live pages; these tests cover link removal only."""
    with patch(
        "src.middleware.link_validation_middleware._resolve_fragments",
        AsyncMock(return_value={}),
    ):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize("block_content", [False, True])
async def test_mixed_links_preserve_prose_metadata_and_non_text_blocks(block_content):
    text = f"Read [the guide]({BAD}) for details.\n- [Missing]({BAD})\n1. <{BAD}>\n- [Valid]({GOOD})\nBare {BAD}.\n"
    expected = f"Read the guide for details.\n- [Valid]({GOOD})\nBare ."
    image = {"type": "image_url", "image_url": {"url": "https://images.example/image"}}
    content = (
        [{"type": "text", "text": text, "extra": "kept"}, image, "More text"]
        if block_content
        else text
    )
    message = AIMessage(
        content=content,
        id="answer",
        response_metadata={"model": "test"},
        additional_kwargs={"custom": True},
    )
    results = [LinkCheckResult(GOOD, True, 200), LinkCheckResult(BAD, False, 404)]
    with patch(TARGET, AsyncMock(return_value=results)):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    final = add_messages(
        [HumanMessage(content="Question"), message], result["messages"]
    )
    assert len(final) == 2
    answer = final[-1]
    assert answer.content == (
        [{"type": "text", "text": expected, "extra": "kept"}, image, "More text"]
        if block_content
        else expected
    )
    assert answer.id == message.id
    assert answer.response_metadata == message.response_metadata
    assert answer.additional_kwargs == message.additional_kwargs
    assert message.content == content


@pytest.mark.asyncio
async def test_malformed_docs_host_is_removed_without_network():
    url = "https://docs.docs.langchain.com/oss/python#intro"
    message = AIMessage(content=f"See [this guide]({url}).", id="answer")
    result = await LinkValidationMiddleware().aafter_model(
        {"messages": [message]}, None
    )
    assert result["messages"][0].content == "See this guide."


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("failed"), TimeoutError(), "budget"])
async def test_validation_failures_preserve_entire_answer(failure):
    message = AIMessage(content=f"[Bad]({BAD}) [Good]({GOOD})", id="answer")

    async def validate(*args):
        if failure == "budget":
            await asyncio.sleep(1)
        else:
            raise failure

    with (
        patch(TARGET, validate),
        patch("src.middleware.link_validation_middleware.VALIDATION_BUDGET", 0.01),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    assert result is None
    assert message.content == f"[Bad]({BAD}) [Good]({GOOD})"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("timeout"),
        httpx.ConnectError("offline"),
        httpx.TooManyRedirects("redirects"),
        RuntimeError("failure"),
    ],
)
async def test_http_failures_are_distinguishable_and_not_cached(error):
    client = AsyncMock()
    client.head.side_effect = error
    url = f"https://example.com/operational-failure/{type(error).__name__}"
    result = await _check_single_url(client, url, 1)
    assert not result.valid
    assert result.operational_failure
    client.head.side_effect = None
    client.head.return_value = httpx.Response(200, request=httpx.Request("HEAD", url))
    recovered = await _check_single_url(client, url, 1)
    assert recovered.valid
    assert not recovered.operational_failure


@pytest.mark.asyncio
async def test_tool_calls_and_non_ai_messages_are_unchanged():
    messages = [
        AIMessage(
            content=f"{BAD} gpt-4.1",
            tool_calls=[{"name": "research", "args": {}, "id": "call"}],
        ),
        HumanMessage(content=BAD),
        AIMessage(content="No links"),
    ]
    for message in messages:
        assert (
            await LinkValidationMiddleware().aafter_model({"messages": [message]}, None)
            is None
        )


class ResearchModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.asyncio
async def test_agent_answers_directly_after_research_and_validates_final_message():
    def research(query: str) -> str:
        """Retrieve a source."""
        return f"Source: {GOOD}"

    model = ResearchModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "research", "args": {"query": "docs"}, "id": "research"}
                ],
            ),
            AIMessage(content=f"Read [valid]({GOOD}) and [missing]({BAD})."),
        ]
    )
    agent = create_agent(
        model, tools=[research], middleware=[LinkValidationMiddleware()]
    )
    with patch(
        TARGET,
        AsyncMock(
            return_value=[
                LinkCheckResult(GOOD, True, 200),
                LinkCheckResult(BAD, False, 404),
            ]
        ),
    ):
        result = await agent.ainvoke({"messages": [HumanMessage(content="Find docs")]})
    answers = [m for m in result["messages"] if isinstance(m, AIMessage)]
    assert len(answers) == 2
    assert answers[-1].content == f"Read [valid]({GOOD}) and missing."
    assert [call["name"] for m in answers for call in m.tool_calls] == ["research"]


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["Guide", "`Guide`"])
async def test_valid_links_leave_answer_unchanged(label):
    message = AIMessage(content=f"[{label}]({GOOD})", id="answer")
    with patch(TARGET, AsyncMock(return_value=[LinkCheckResult(GOOD, True, 200)])):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    assert result is None
    assert message.content == f"[{label}]({GOOD})"


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize("label", ["文档", "`文档`"])
async def test_fullwidth_closed_links_preserve_following_prose(valid, label):
    url = "https://docs.langchain.com/oss/python/langchain/overview"
    code = f"``[{label}]({url}）``\n```markdown\n[{label}]({url}）\n```\n"
    text = code + f"参见[{label}]({url}）这是中文\n- [{label}]({url}）"

    def respond(request):
        status = 200 if valid and str(request.url) == url else 404
        return httpx.Response(status, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with (
        patch("src.tools.link_check_tools._cache", {}),
        patch("src.tools.link_check_tools.httpx.AsyncClient", return_value=client),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=text)]}, None
        )
    expected = (
        f"参见[{label}]({url})这是中文\n- [{label}]({url})"
        if valid
        else f"参见{label}这是中文"
    )
    assert result["messages"][0].content == code + expected


@pytest.mark.asyncio
@pytest.mark.parametrize("fence, closing", [("```", "```"), ("~~~", "~~~~")])
async def test_code_and_reachable_endpoints_survive_invalid_prose_links(fence, closing):
    docs_mcp = "https://docs.langchain.com/mcp"
    reference_mcp = "https://reference.langchain.com/mcp"
    code = (
        f'{fence}json\r\n{{"servers": [{{"url": "{docs_mcp}"}}, '
        f'{{"url": "{reference_mcp}"}}]}}\r\n{closing}\r\n'
        '```python\nChatOpenAI(base_url="https://api.example.com/v1")\n```\n'
        "```yaml\nurl: http://localhost:2024\n```\n"
        f'Inline `{BAD}` and ``url="{BAD}"``.\n'
    )
    offline = "https://offline.example/endpoint"
    prose = f"[Missing]({BAD}) [Docs]({docs_mcp}) <{reference_mcp}> {offline}"
    message = AIMessage(content=code + prose)

    def respond(request):
        url = str(request.url)
        if url == offline:
            raise httpx.ConnectError("offline", request=request)
        status = 405 if url in (docs_mcp, reference_mcp) else 404
        return httpx.Response(status, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with (
        patch("src.tools.link_check_tools._cache", {}),
        patch("src.tools.link_check_tools.httpx.AsyncClient", return_value=client),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    assert result["messages"][0].content == code + (
        f"Missing [Docs]({docs_mcp}) <{reference_mcp}> {offline}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ['URL: "', '- "'])
@pytest.mark.parametrize("suffix", ['"', "'", "}", "]", ")", "."])
async def test_bare_url_removal_preserves_surrounding_delimiters(prefix, suffix):
    message = AIMessage(content=f"{prefix}{BAD}{suffix}")

    async def validate(urls, timeout):
        return [LinkCheckResult(url, False, 404) for url in urls if url == BAD]

    with patch(TARGET, validate):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    assert result["messages"][0].content == f"{prefix}{suffix}"


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["docs.langchain.com", "example.com"])
@pytest.mark.parametrize("status", [401, 403, 405, 404, 410, 500])
async def test_reachable_http_responses_and_invalid_pages(host, status):
    url = f"https://{host}/status/{status}"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status))
    ) as client:
        with patch("src.tools.link_check_tools._cache", {}):
            result = await _check_single_url(client, url, 1)
    assert result.valid == (status in (401, 403, 405))
    assert result.status_code == status
    assert not result.operational_failure


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "heading",
    [
        "Relevant docs:",
        "relevant DOCS",
        "**Relevant docs:**",
        "**Relevant docs**",
        "**Relevant docs**:",
    ],
)
@pytest.mark.parametrize(
    "links",
    [
        f"- [Missing]({BAD})\n1. <{BAD}>\n",
        f"- {BAD}\n",
        f"<{BAD}>\n",
        f"- [`Missing`]({BAD})\n",
    ],
)
@pytest.mark.parametrize("block_content", [False, True])
async def test_all_invalid_docs_remove_empty_heading(heading, links, block_content):
    text = f"Complete answer.\n\n{heading}\n\n{links}  \n"
    content = [{"type": "text", "text": text}] if block_content else text
    with patch(TARGET, AsyncMock(return_value=[LinkCheckResult(BAD, False, 404)])):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=content)]}, None
        )
    expected = "Complete answer."
    assert result["messages"][0].content == (
        [{"type": "text", "text": expected}] if block_content else expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item", [f"- [Valid]({GOOD})", f"1. [Valid]({GOOD}) with `code`"]
)
async def test_remaining_docs_keep_heading(item):
    text = f"Complete answer.\n\n**Relevant docs:**\n\n- [Missing]({BAD})\n{item}\n"
    with patch(
        TARGET,
        AsyncMock(
            return_value=[
                LinkCheckResult(BAD, False, 404),
                LinkCheckResult(GOOD, True, 200),
            ]
        ),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=text)]}, None
        )
    assert (
        result["messages"][0].content
        == f"Complete answer.\n\n**Relevant docs:**\n\n{item}"
    )


@pytest.mark.asyncio
async def test_empty_heading_cleanup_preserves_sections_and_code():
    code = f"```markdown\nRelevant docs:\n- [Missing]({BAD})\n```\n"
    text = f"Answer with `Relevant docs:`.\n\n{code}\nRelevant docs:\n- [Missing]({BAD})\n\nOther resources:\n- [Valid]({GOOD})\n\n{code}"
    with patch(
        TARGET,
        AsyncMock(
            return_value=[
                LinkCheckResult(BAD, False, 404),
                LinkCheckResult(GOOD, True, 200),
            ]
        ),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=text)]}, None
        )
    assert (
        result["messages"][0].content
        == f"Answer with `Relevant docs:`.\n\n{code}\n\nOther resources:\n- [Valid]({GOOD})\n\n{code}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["`Missing`", "Guide to `Missing`", "``Missing``"])
async def test_code_labelled_links_preserve_standalone_code(label):
    code = (
        f"```markdown\n[{label}]({BAD})\n```\n"
        f"Standalone ```[{label}]({BAD})``` and `{BAD}`.\n"
    )
    text = code + f"Read [{label}]({BAD}) and [`Valid`]({GOOD})."
    with patch(
        TARGET,
        AsyncMock(
            return_value=[
                LinkCheckResult(BAD, False, 404),
                LinkCheckResult(GOOD, True, 200),
            ]
        ),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=text)]}, None
        )
    assert result["messages"][0].content == (
        code + f"Read {label} and [`Valid`]({GOOD})."
    )


@pytest.mark.asyncio
async def test_code_only_urls_are_not_validated():
    text = f"```markdown\n[`Missing`]({BAD})\n```\nStandalone `{BAD}`."
    with patch(TARGET, AsyncMock(return_value=[LinkCheckResult(BAD, False, 404)])):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=text)]}, None
        )
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,path",
    [
        ("docs.langsmith.com", "/tracing"),
        ("docs.langsmith", "/llm-gateway-data-policy"),
        ("docs.link", "/oss/python/concepts/human-in-the-loop"),
    ],
)
@pytest.mark.parametrize("block_content", [False, True])
@pytest.mark.parametrize("outcome", ["valid", "operational", "failure", "budget"])
async def test_canonical_hosts_persist_across_validation_outcomes(
    host, path, block_content, outcome
):
    old = f"http://{host}{path}?view=all#details"
    prefix = "/langsmith" if host.startswith("docs.langsmith") else ""
    new = f"https://docs.langchain.com{prefix}{path}?view=all#details"
    text = f'[`Guide`]({old} "Title") <{old}> {old}.\n`{old}`\n```text\n{old}\n```'
    expected = text.replace(old, new, 3)
    image = {"type": "image_url", "image_url": {"url": old}}
    content = (
        [{"type": "text", "text": text, "extra": True}, image, text]
        if block_content
        else text
    )
    message = AIMessage(content=content, id="answer", response_metadata={"kept": True})

    async def validate(urls, timeout):
        assert urls == [new]
        if outcome == "failure":
            raise RuntimeError("offline")
        if outcome == "budget":
            await asyncio.sleep(1)
        return [
            LinkCheckResult(
                new, outcome == "valid", operational_failure=outcome == "operational"
            )
        ]

    with (
        patch(TARGET, validate),
        patch("src.middleware.link_validation_middleware.VALIDATION_BUDGET", 0.01),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [message]}, None
        )
    answer = result["messages"][0]
    assert answer.content == (
        [{"type": "text", "text": expected, "extra": True}, image, expected]
        if block_content
        else expected
    )
    assert answer.id == message.id
    assert answer.response_metadata == message.response_metadata
    assert message.content == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,path,expected",
    [
        ("docs.langsmith.com", "/langsmith/tracing", "/langsmith/tracing"),
        (
            "docs.langsmith",
            "/llm-gateway-data-policy",
            "/langsmith/llm-gateway-data-policy",
        ),
        ("docs.langsmith", "/langsmith", "/langsmith"),
        ("docs.langsmith", "/langsmith/tracing", "/langsmith/tracing"),
        ("docs.langsmith", "/langsmith-extra", "/langsmith/langsmith-extra"),
        (
            "docs.link",
            "/oss/python/concepts/human-in-the-loop",
            "/oss/python/concepts/human-in-the-loop",
        ),
        ("docs.link", "/langsmith/tracing", "/langsmith/tracing"),
        ("docs.link", "/langgraph-platform/deploy", "/langgraph-platform/deploy"),
        ("docs.link", "/labs/guide", "/labs/guide"),
        (
            "docs.langgraph.com",
            "/oss/python/langgraph/overview",
            "/oss/python/langgraph/overview",
        ),
        ("docs.lanchain.com", "/guide", "/guide"),
        ("docs.langchian.com", "/guide", "/guide"),
    ],
)
async def test_documentation_aliases_and_typos_are_checked_at_canonical_host(
    host, path, expected
):
    original = f"https://{host}{path}?a=b#section"
    canonical = f"https://docs.langchain.com{expected}?a=b#section"

    async def validate(urls, timeout):
        assert urls == [canonical]
        return [LinkCheckResult(canonical, True)]

    with patch(TARGET, validate):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=f"Relevant docs:\n- [Guide]({original})")]},
            None,
        )
    assert result["messages"][0].content == f"Relevant docs:\n- [Guide]({canonical})"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host",
    [
        "reference.langchain.com",
        "api.lanchain.com",
        "docs.example.com",
        "docs.langchain.com.evil.com",
        "docs.langchain.org",
    ],
)
async def test_other_hosts_are_not_corrected(host):
    original = f"https://{host}/guide#section"

    async def validate(urls, timeout):
        assert urls == [original]
        return [LinkCheckResult(original, True)]

    with patch(TARGET, validate):
        assert (
            await LinkValidationMiddleware().aafter_model(
                {"messages": [AIMessage(content=original)]}, None
            )
            is None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "original,checked",
    [
        ("https://docs.link/guide", "https://docs.link/guide"),
        ("https://docs.link/oss", "https://docs.link/oss"),
        ("https://docs.link/oss-extra/x", "https://docs.link/oss-extra/x"),
        ("https://example.link/oss/x", "https://example.link/oss/x"),
        ("https://docs.link/oss/missing", "https://docs.langchain.com/oss/missing"),
        (
            "https://docs.langsmith/missing",
            "https://docs.langchain.com/langsmith/missing",
        ),
    ],
)
async def test_unrecognized_and_repaired_urls_are_removed_when_invalid(
    original, checked
):
    async def validate(urls, timeout):
        assert urls == [checked]
        return [LinkCheckResult(checked, False, 404)]

    with patch(TARGET, validate):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=f"See [guide]({original}).")]}, None
        )
    assert result["messages"][0].content == "See guide."


@pytest.mark.asyncio
async def test_redirect_rejection_and_official_timeout_in_final_answer():
    invented = "https://docs.lanchain.com/sandboxes"
    requested = "https://docs.langchain.com/sandboxes"
    official = "https://docs.langchain.com/langsmith/tracing"

    def respond(request):
        if str(request.url) == official:
            raise httpx.ReadTimeout("offline", request=request)
        if str(request.url) == requested:
            return httpx.Response(302, headers={"Location": "/langsmith/observability"})
        return httpx.Response(200, text="<title>Observability</title>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with (
        patch("src.tools.link_check_tools._cache", {}),
        patch("src.tools.link_check_tools.httpx.AsyncClient", return_value=client),
    ):
        result = await LinkValidationMiddleware().aafter_model(
            {
                "messages": [
                    AIMessage(
                        content=f"Read [sandboxes]({invented}) and [tracing]({official})."
                    )
                ]
            },
            None,
        )
    assert result["messages"][0].content == f"Read sandboxes and [tracing]({official})."


@pytest.mark.parametrize(
    "text",
    [
        "参见[文档](https://docs.langchain.com/oss/python/langchain/overview）这是中文"
        * 20,
        "[unclosed](https://docs.langchain.com/" + "a" * 5000,
        "[x](https://docs.langchain.com/a(b)c(d)e(f)g(h)i(j)k(l)m(n)o(p)q" + "r" * 200,
    ],
)
def test_unclosed_markdown_links_scan_in_linear_time(text):
    import time

    from src.middleware.link_validation_middleware import (
        _LINK,
        _canonicalize_links,
        _segments,
    )

    started = time.perf_counter()
    canonical = _canonicalize_links(text)
    for code, segment in _segments(canonical):
        if not code:
            list(_LINK.finditer(segment))
    assert time.perf_counter() - started < 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "destination",
    [
        "data:text/markdown;charset=utf-8,%23%20Translated%20document",
        "javascript:alert('download')",
        "blob:https://example.com/document",
        "JaVaScRiPt:alert('download')",
        "custom+export:document",
    ],
)
@pytest.mark.parametrize("wrapper", ["{}", '<{}> "Document"'])
@pytest.mark.parametrize("prefix", ["", "- "])
async def test_unsupported_markdown_destinations_preserve_labels(
    destination, wrapper, prefix
):
    link = f"[`Download document`]({wrapper.format(destination)})"
    code = f"`{link}`\n```markdown\n{link}\n```\n"
    message = AIMessage(content=code + prefix + link)
    result = await LinkValidationMiddleware().aafter_model(
        {"messages": [message]}, None
    )
    assert result["messages"][0].content == code + prefix + "`Download document`"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_unsupported_links_are_removed_independently_of_web_validation(failure):
    text = (
        f"[Download](data:text/markdown,%23%20Document) [Docs]({GOOD}) "
        f"[Missing]({BAD}) [Contact](mailto:help@example.com)"
    )
    validator = AsyncMock(
        side_effect=RuntimeError("offline") if failure else None,
        return_value=[
            LinkCheckResult(GOOD, True, 200),
            LinkCheckResult(BAD, False, 404),
        ],
    )
    with patch(TARGET, validator):
        result = await LinkValidationMiddleware().aafter_model(
            {"messages": [AIMessage(content=text)]}, None
        )
    missing = f"[Missing]({BAD})" if failure else "Missing"
    assert result["messages"][0].content == (
        f"Download [Docs]({GOOD}) {missing} [Contact](mailto:help@example.com)"
    )


@pytest.mark.asyncio
async def test_mailto_and_relative_markdown_links_are_unchanged():
    text = "[Contact](mailto:help@example.com) [Section](#section) [Page](/page)"
    result = await LinkValidationMiddleware().aafter_model(
        {"messages": [AIMessage(content=text)]}, None
    )
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("continuation", [False, True])
async def test_page_translation_renders_components_in_final_answer(continuation):
    fence = "```mdx\n<LayoutGrid>示例</LayoutGrid>\n```\n"
    text = (
        "# 消息\n"
        '<Icon icon="user" size={16} />\n'
        '<Tip>保留 `<Tip>` 和 <Tooltip tip="详细信息">提示</Tooltip>。</Tip>\n'
        "<LayoutGrid columns={2}>\n布局说明\n"
        '<Tabs><Tab title="Python">\n'
        f'{fence}</Tab><Tab title="JavaScript">第二个示例</Tab></Tabs>\n'
        "</LayoutGrid>\n<LayoutDivider />\n"
        '<CardGroup><Card title="指南" href="/guide#intro">阅读指南</Card></CardGroup>\n'
        '<Accordion title="详情">阅读详情</Accordion>\n'
        '<CodeGroup><Tab title="`invoke`">调用</Tab></CodeGroup>\n'
        '<Steps><Step title="准备">第一步的说明</Step>'
        '<Step title="运行">第二步的说明</Step></Steps>\n'
        "下一节：工具消息"
    )
    request = (
        "翻译Messages\n\n---\n"
        "Note: The user is asking this question while viewing the following documentation page: "
        "https://docs.langchain.com/oss/python/langchain/messages"
    )
    messages = [HumanMessage(content=request)]
    if continuation:
        messages.extend(
            [
                AIMessage(content="下一节：消息类型"),
                HumanMessage(content="继续"),
            ]
        )
    agent = create_agent(
        FakeMessagesListChatModel(
            responses=[AIMessage(content=[{"type": "text", "text": text}])]
        ),
        middleware=[LinkValidationMiddleware()],
    )
    result = await agent.ainvoke({"messages": messages})
    translated = result["messages"][-1].content[0]["text"]
    assert fence in translated
    assert "> **提示:**\n> 保留 `<Tip>` 和 提示 (详细信息)。" in translated
    assert "**Python**" in translated and "**JavaScript**" in translated
    assert translated.index("布局说明") < translated.index("**Python**")
    assert translated.index("**Python**") < translated.index(fence)
    assert translated.index(fence) < translated.index("**JavaScript**")
    assert "第二个示例" in translated
    assert "- [指南](</guide#intro>)" in translated
    assert "阅读指南" in translated
    assert "**详情**" in translated and "阅读详情" in translated
    assert "**`invoke`**" in translated and "调用" in translated
    assert "1. **准备**" in translated and "第一步的说明" in translated
    assert "2. **运行**" in translated and "第二步的说明" in translated
    assert "<" not in translated.replace(fence, "").replace("`<Tip>`", "").replace(
        "</guide#intro>", ""
    )
    assert translated.endswith("下一节：工具消息")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text",
    [
        "Explain this page\n---\nNote: Viewing https://docs.langchain.com/page",
        "Translate this paragraph\n---\nNote: Viewing https://docs.langchain.com/page",
        "Translate this page at https://example.com/?next=https://docs.langchain.com/page",
        "Translate this page at https://reference.langchain.com/page",
        "Translate this page\n---\nNote: Viewing https://example.com/?next=https://docs.langchain.com/page",
        "Translate this page\n---\nNote: Viewing https://example.com/?next=https://reference.langchain.com/page",
        "Translate this page\n---\nNote: Viewing http://docs.langchain.com/page",
    ],
)
async def test_component_markup_outside_full_page_translations_is_unchanged(
    request_text,
):
    result = await LinkValidationMiddleware().aafter_model(
        {
            "messages": [
                HumanMessage(content=request_text),
                AIMessage(content="<Tip>Text</Tip>"),
            ]
        },
        None,
    )
    assert result is None


@pytest.mark.asyncio
async def test_final_answer_grounds_model_ids_in_user_messages_and_docs():
    docs = ToolMessage(
        name="read_integration_page",
        tool_call_id="docs",
        content=(
            "Page: https://docs.langchain.com/oss/python/integrations/chat/openai\n"
            "Title: ChatOpenAI\n"
            "```python\nclient = ChatOpenAI(model='gpt-4.1', temperature=0)\n```\n"
            "`gemini-2.5-flash-lite`, `anthropic:claude-sonnet-4-5`, "
            "`ollama:llama3.2` and `mistralai:mistral-large-latest`."
        ),
    )
    code = (
        "```python\nclient = ChatOpenAI(model='gpt-4o', temperature=0)\n"
        "other = ChatOpenAI(model='gpt-4o', temperature=1)\n```"
    )
    prose = (
        "Keep `openai:o3-mini`, `anthropic:claude-sonnet-4-5`, `llama3.2`, "
        "and `mistralai:mistral-large-latest`. "
        "Check `gemini-2.5-flash`, `bedrock:claude-sonnet-4-5`, and `o4-mini`."
    )
    answer = AIMessage(
        id="answer",
        content=[{"type": "text", "text": code, "extra": True}, prose],
    )
    messages = [
        HumanMessage(content="I already use o3-mini."),
        AIMessage(content="You could use gemini-2.5-flash."),
        ToolMessage(
            name="search_support_articles", content="o4-mini", tool_call_id="kb"
        ),
        docs,
        answer,
    ]
    result = await LinkValidationMiddleware().aafter_model({"messages": messages}, None)
    final = add_messages(messages, result["messages"])[-1]
    assert final.content == [
        {
            "type": "text",
            "text": (
                "```python\nclient = ChatOpenAI(model='gpt-4.1', temperature=0)\n"
                "other = ChatOpenAI(model='<model-id-from-docs>', temperature=1)\n```"
            ),
            "extra": True,
        },
        (
            "Keep `openai:o3-mini`, `anthropic:claude-sonnet-4-5`, `llama3.2`, "
            "and `mistralai:mistral-large-latest`. "
            "Check `<model-id-from-docs>`, `<model-id-from-docs>`, "
            "and `<model-id-from-docs>`.\n\n"
            "Replace `<model-id-from-docs>` with a model ID documented for your use case."
        ),
    ]
