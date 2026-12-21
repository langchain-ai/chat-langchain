"""Tests for bounded documentation search results."""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from src.middleware.docs_read_cleanup_middleware import DocsReadCleanupMiddleware
from src.middleware.search_result_trim_middleware import SearchResultTrimMiddleware


@pytest.fixture
def search_payload():
    return "\n\n".join(
        f"Title: Result {index}\n"
        f"Link: https://docs.langchain.com/page-{index}\n"
        f"Page: /page-{index}\n"
        f"Content: {'documentation ' * 2000}"
        for index in range(10)
    )


def invoke_middleware(
    message, tool_name="search_docs_by_lang_chain", asynchronous=False, middleware=None
):
    request = SimpleNamespace(tool_call={"name": tool_name})
    middleware = middleware or SearchResultTrimMiddleware()
    calls = []

    def handler(received):
        calls.append(received)
        return message

    async def async_handler(received):
        return handler(received)

    if asynchronous:
        result = asyncio.run(middleware.awrap_tool_call(request, async_handler))
    else:
        result = middleware.wrap_tool_call(request, handler)
    assert calls == [request]
    return result


def assert_trimmed(text):
    assert len(text) < 5000
    sections = text.split("Title: ")[1:]
    assert len(sections) == 10
    for index, section in enumerate(sections):
        assert section.startswith(f"Result {index}\n")
        assert f"Link: https://docs.langchain.com/page-{index}\n" in section
        assert f"Page: /page-{index}\n" in section
        snippet = section.split("Content: ", 1)[1].rstrip()
        assert snippet.endswith("...")
        assert len(snippet[:-3]) <= 300


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("text_blocks", [False, True])
def test_ten_results_preserve_metadata_with_bounded_snippets(
    search_payload, asynchronous, text_blocks
):
    content = (
        [{"type": "text", "text": search_payload, "extra": "keep"}]
        if text_blocks
        else search_payload
    )
    message = ToolMessage(
        content=content,
        tool_call_id="search-1",
        name="search_docs_by_lang_chain",
        id="message-1",
        artifact={"source": "docs"},
    )
    result = invoke_middleware(message, asynchronous=asynchronous)
    text = result.content[0]["text"] if text_blocks else result.content
    assert_trimmed(text)
    assert message.content == content
    assert result.model_dump(exclude={"content"}) == message.model_dump(
        exclude={"content"}
    )
    if text_blocks:
        assert result.content[0]["extra"] == "keep"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_non_target_tool_is_untouched(search_payload, asynchronous):
    message = ToolMessage(content=search_payload, tool_call_id="support-1")
    assert (
        invoke_middleware(message, "search_support_articles", asynchronous) is message
    )


@pytest.mark.parametrize(
    "content",
    [
        "No results found.",
        "Content: a response without a result title",
        "Title: Missing content\nLink: https://docs.langchain.com\nPage: /docs",
        "Title: Malformed content\nContent without colon\nLink: link\nPage: /page",
        "Title: Empty\nContent:\nLink: link\nPage: /page",
        "Title: Short\nContent: short snippet\nLink: link\nPage: /page",
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True])
def test_missing_malformed_and_short_content_is_unchanged(content, asynchronous):
    message = ToolMessage(content=content, tool_call_id="search-1")
    assert invoke_middleware(message, asynchronous=asynchronous).content == content


def test_metadata_after_content_and_following_results_survives():
    text = (
        f"Title: First\nContent: {'x' * 2000}\nLink: first\nPage: /first\n"
        "Title: Second\nLink: second\nPage: /second\nContent: short"
    )
    result = invoke_middleware(ToolMessage(content=text, tool_call_id="search-1"))
    assert result.content == (
        f"Title: First\nContent: {'x' * 300}...\nLink: first\nPage: /first\n"
        "Title: Second\nLink: second\nPage: /second\nContent: short"
    )


@pytest.mark.parametrize("leading_whitespace", [False, True])
def test_large_whitespace_content_is_also_bounded(leading_whitespace):
    body = " " * 100000 + "short" if leading_whitespace else "short" + " " * 100000
    content = f"Title: Result\nLink: link\nPage: /page\nContent: {body}"
    result = invoke_middleware(ToolMessage(content=content, tool_call_id="search-1"))
    snippet = "..." if leading_whitespace else "short..."
    assert (
        result.content == f"Title: Result\nLink: link\nPage: /page\nContent: {snippet}"
    )


def test_non_text_and_malformed_text_blocks_are_unchanged():
    content = [
        {"type": "image_url", "image_url": {"url": "https://example.com/image"}},
        {"type": "text"},
        {"type": "text", "text": None},
        "plain content",
    ]
    result = invoke_middleware(ToolMessage(content=content, tool_call_id="search-1"))
    assert result.content == content


@pytest.mark.parametrize("asynchronous", [False, True])
def test_command_result_is_unchanged(asynchronous):
    command = Command(update={"messages": []})
    assert invoke_middleware(command, asynchronous=asynchronous) is command


@pytest.mark.parametrize("asynchronous", [False, True])
def test_trims_mcp_prefixed_docs_search(search_payload, asynchronous):
    message = ToolMessage(content=search_payload, tool_call_id="call-1")
    result = invoke_middleware(
        message,
        tool_name="langchainDocs_search_docs_by_lang_chain",
        asynchronous=asynchronous,
    )
    assert len(result.content) < 5000
    assert result.content.count("...") == 10


def test_ignores_tools_that_only_contain_the_name(search_payload):
    message = ToolMessage(content=search_payload, tool_call_id="call-1")
    result = invoke_middleware(message, tool_name="search_docs_by_lang_chainx")
    assert result.content == message.content


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("text_blocks", [False, True])
def test_docs_read_omits_component_and_keeps_prose(asynchronous, text_blocks):
    text = (
        "exit: 0\n--- stdout ---\n"
        "4-Intro\n"
        "5:export const PatternEmbed = (props) => {\n"
        "6-  const literal = '};';\n"
        "7-  const template = `outer ${`inner\n"
        "8-};\n"
        "9-`}\n"
        "10-};\n"
        "11-`;\n"
        "12-  /*\n"
        "13-};\n"
        "14-  */\n"
        "15-  // };\n"
        "16-  const callback = () => {\n"
        "17-  };\n"
        "18-  return <div>{callback()}</div>;\n"
        "19-};\n"
        "20:## Core capabilities\n"
        "21-Agents can plan.\n"
        "22-\n"
        "23-```jsx\n"
        "24-export const Example = () => {\n"
        "25-};\n"
        "26-```\n"
    )
    image = {"type": "image_url", "image_url": {"url": "https://example.com/image"}}
    content = (
        [{"type": "text", "text": text, "extra": "keep"}, image]
        if text_blocks
        else text
    )
    message = ToolMessage(content=content, tool_call_id="read-1", artifact={"key": 1})
    name = "query_docs_filesystem_docs_by_lang_chain"
    result = invoke_middleware(
        message,
        f"langchainDocs_{name}" if text_blocks else name,
        asynchronous,
        DocsReadCleanupMiddleware(),
    )
    cleaned = result.content[0]["text"] if text_blocks else result.content
    expected = (
        "exit: 0\n--- stdout ---\n4-Intro\n"
        "5:[MDX component PatternEmbed omitted (15 visible lines). "
        "Use rg -n '^#{1,3} ' and read the relevant line range for prose.]\n"
        "20:## Core capabilities\n21-Agents can plan.\n22-\n"
        "23-```jsx\n24-export const Example = () => {\n25-};\n26-```\n"
    )
    assert cleaned == expected
    assert message.content == content
    assert result.model_dump(exclude={"content"}) == message.model_dump(
        exclude={"content"}
    )
    if text_blocks:
        assert result.content[0]["extra"] == "keep"
        assert result.content[1] == image


@pytest.mark.parametrize(
    "tail",
    [
        "",
        "\n",
        "\n... (output truncated)",
        "\n--- stderr ---\nrg: read failed\n",
        "\n--\n737:Deep Agents is an agent harness.\n",
        "\n==> another.mdx <==\n## Next page\n",
    ],
)
def test_docs_read_omits_visible_fragment_and_preserves_output_boundary(tail):
    message = ToolMessage(
        content="## Overview\nexport const PatternEmbed = () => {\n  const text = 'partial"
        + tail,
        tool_call_id="read-1",
    )
    result = invoke_middleware(
        message,
        "query_docs_filesystem_docs_by_lang_chain",
        middleware=DocsReadCleanupMiddleware(),
    )
    assert result.content == (
        "## Overview\n[MDX component PatternEmbed omitted (2 visible lines). "
        "Use rg -n '^#{1,3} ' and read the relevant line range for prose.]" + tail
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_docs_read_cleanup_passes_through_other_tools_and_commands(asynchronous):
    message = ToolMessage(
        content="export const Example = () => {", tool_call_id="read-1"
    )
    command = Command(update={"messages": []})
    middleware = DocsReadCleanupMiddleware()
    assert invoke_middleware(message, "read_file", asynchronous, middleware) is message
    assert (
        invoke_middleware(
            command,
            "query_docs_filesystem_docs_by_lang_chain",
            asynchronous,
            middleware,
        )
        is command
    )


def test_docs_read_keeps_disjoint_rg_matches_after_component_declaration():
    message = ToolMessage(
        content="5:export const PatternEmbed = () => {\n737:Deep Agents is an agent harness.\n",
        tool_call_id="read-1",
    )
    result = invoke_middleware(
        message,
        "query_docs_filesystem_docs_by_lang_chain",
        middleware=DocsReadCleanupMiddleware(),
    )
    assert "PatternEmbed omitted (1 visible lines)" in result.content
    assert result.content.endswith("737:Deep Agents is an agent harness.\n")
