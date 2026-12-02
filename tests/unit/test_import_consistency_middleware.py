"""Tests for documentation-grounded final-answer imports."""

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.middleware.import_consistency_middleware import ImportConsistencyMiddleware


async def check(answer, docs, **kwargs):
    message = AIMessage(
        content=answer, id="answer", response_metadata={"kept": True}, **kwargs
    )
    result = await ImportConsistencyMiddleware().aafter_model(
        {
            "messages": [
                HumanMessage(content="Help"),
                ToolMessage(content=docs, tool_call_id="docs"),
                message,
            ]
        },
        None,
    )
    if result is None:
        return answer
    updated = result["messages"][0]
    assert updated.id == message.id
    assert updated.response_metadata == message.response_metadata
    assert message.content == answer
    return updated.content


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks", [False, True])
async def test_corrects_documented_import_and_preserves_content(blocks):
    text = "Prose\n```python\nfrom deepagents.middleware import TodoListMiddleware\nagent = build()\n```\nEnd"
    expected = text.replace("deepagents.middleware", "langchain.agents.middleware")
    image = {"type": "image_url", "image_url": {"url": "https://example.com/image"}}
    answer = (
        [{"type": "text", "text": text, "extra": "kept"}, image, "tail"]
        if blocks
        else text
    )
    expected = (
        [{"type": "text", "text": expected, "extra": "kept"}, image, "tail"]
        if blocks
        else expected
    )
    assert (
        await check(
            answer, "from langchain.agents.middleware import TodoListMiddleware"
        )
        == expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_stream_writer_duplicate_removed(reverse):
    lines = [
        "from langchain.config import get_stream_writer",
        "from langgraph.config import get_stream_writer",
    ]
    if reverse:
        lines.reverse()
    answer = "```python\n" + "\n".join(lines) + "\n```"
    assert (
        await check(answer, "from langgraph.config import get_stream_writer")
        == "```python\nfrom langgraph.config import get_stream_writer\n```"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module,name,docs",
    [
        (
            "langchain.messages",
            "AIMessage",
            "from langchain_core.messages import AIMessage",
        ),
        (
            "langchain_core.messages",
            "AIMessage",
            "from langchain.messages import AIMessage",
        ),
        ("langgraph.constants", "START, END", "from langgraph.graph import START, END"),
        ("langgraph.graph", "START, END", "from langgraph.constants import START, END"),
        ("unknown", "Missing", "from correct import Other"),
        ("wrong", "Thing", "from one import Thing\nfrom two import Thing"),
    ],
)
async def test_preserves_valid_unknown_and_ambiguous_imports(module, name, docs):
    answer = f"```python\nfrom {module} import {name}\n```"
    assert await check(answer, docs) == answer


@pytest.mark.asyncio
async def test_graph_equivalence_only_applies_to_sentinels():
    assert (
        await check(
            "```python\nfrom langgraph.constants import StateGraph\n```",
            "from langgraph.graph import StateGraph",
        )
        == "```python\nfrom langgraph.graph import StateGraph\n```"
    )


@pytest.mark.asyncio
async def test_multiline_aliases_and_mixed_sources():
    answer = "```python\nfrom wrong import (\n    First as F,\n    Second,\n)\n```"
    assert (
        await check(answer, "from one import First\nfrom two import Second")
        == "```python\nfrom one import First as F\nfrom two import Second\n```"
    )


@pytest.mark.asyncio
async def test_only_fenced_code_and_current_turn_tools_are_used():
    answer = "from wrong import Thing\n`from wrong import Thing`\n```python\nfrom wrong import Thing\n```"
    docs = [{"type": "text", "text": "from right import Thing"}]
    assert await check(answer, docs) == answer.replace(
        "```python\nfrom wrong", "```python\nfrom right"
    )
    result = await ImportConsistencyMiddleware().aafter_model(
        {
            "messages": [
                ToolMessage(content="from right import Thing", tool_call_id="old"),
                HumanMessage(content="New"),
                AIMessage(content=answer),
            ]
        },
        None,
    )
    assert result is None


@pytest.mark.asyncio
async def test_non_final_messages_and_tool_calls_are_untouched():
    answer = "```python\nfrom wrong import Thing\n```"
    assert (
        await check(
            answer,
            "from right import Thing",
            tool_calls=[{"name": "read", "args": {}, "id": "call"}],
        )
        == answer
    )
    for messages in [
        [],
        [AIMessage(content=answer), HumanMessage(content="Next")],
        [
            AIMessage(content=answer),
            ToolMessage(content="from right import Thing", tool_call_id="call"),
        ],
    ]:
        assert (
            await ImportConsistencyMiddleware().aafter_model(
                {"messages": messages}, None
            )
            is None
        )


@pytest.mark.asyncio
async def test_registered_hook_replaces_message_in_agent_state():
    answer = "```python\nfrom wrong import Thing\n```"
    agent = create_agent(
        FakeMessagesListChatModel(responses=[AIMessage(content=answer)]),
        middleware=[ImportConsistencyMiddleware()],
    )
    result = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content="Help"),
                ToolMessage(content="from right import Thing", tool_call_id="docs"),
            ]
        }
    )
    assert result["messages"][-1].content == answer.replace("wrong", "right")
    assert len(result["messages"]) == 3


@pytest.mark.asyncio
async def test_import_text_in_python_string_is_preserved():
    answer = '```python\nexample = """\nfrom wrong import Thing\n"""\nfrom wrong import Thing\n```'
    expected = '```python\nexample = """\nfrom wrong import Thing\n"""\nfrom right import Thing\n```'
    assert await check(answer, "from right import Thing") == expected
