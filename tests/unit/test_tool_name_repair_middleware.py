"""Test tool-name repair and bounded invalid-call recovery through an agent graph."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import Field

from src.middleware.tool_name_repair_middleware import ToolNameRepairMiddleware

DOCS = "langchainDocs_query_docs_filesystem_docs_by_lang_chain"


class RecordingModel(FakeMessagesListChatModel):
    tool_bindings: list[list] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.tool_bindings.append(list(tools))
        return self


def call(name, index=0, args=None):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args or {"query": "langgraph"}, "id": str(index)}
        ],
    )


def graph_for(responses, names=(DOCS,)):
    def read(query: str) -> str:
        return "LangGraph documentation"

    model = RecordingModel(responses=responses)
    graph = create_agent(
        model=model,
        tools=[
            StructuredTool.from_function(read, name=name, description="Read docs")
            for name in names
        ],
        middleware=[ToolNameRepairMiddleware()],
    )
    return graph, model


def invoke(graph, asynchronous, messages=None):
    inputs = {"messages": messages or [HumanMessage("Find LangGraph documentation")]}
    config = {"recursion_limit": 12}
    return (
        asyncio.run(graph.ainvoke(inputs, config))
        if asynchronous
        else graph.invoke(inputs, config)
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "name, names, expected",
    [
        ("langgraphDocs_query_docs_filesystem_docs_by_lang_chain", (DOCS,), DOCS),
        (
            "langgraphDocs_query_docs_filesystem_docs_by_lang_chain =garbled",
            (DOCS,),
            DOCS,
        ),
        (DOCS + "=query", (DOCS,), DOCS),
        ("other_query_docs_filesystem_docs_by_lang_chain", (DOCS,), DOCS),
        (DOCS, (DOCS,), DOCS),
        ("unknown", (DOCS,), "unknown"),
        ("other_read", ("first_read", "second_read"), "other_read"),
    ],
)
def test_names_resolve_only_to_unique_bound_tools(
    asynchronous, name, names, expected, monkeypatch
):
    original = call(name)
    graph, _ = graph_for([original, AIMessage(content="Answer")], names)
    run = SimpleNamespace(metadata={})
    monkeypatch.setattr(
        "src.middleware.tool_name_repair_middleware.ls.get_current_run_tree",
        lambda: run,
    )
    state = invoke(graph, asynchronous)
    emitted = next(m for m in state["messages"] if isinstance(m, AIMessage))
    result = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert emitted.tool_calls[0] == {**original.tool_calls[0], "name": expected}
    assert original.tool_calls[0]["name"] == name
    assert ("is not a valid tool" in result.text) == (expected not in names)
    assert bool(run.metadata.get("tool_name_repaired")) == (expected != name)
    assert state["messages"][-1].content == "Answer"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ignores_disabled_tools", [False, True])
def test_third_identical_failure_finishes_without_tools(
    asynchronous, ignores_disabled_tools
):
    final = (
        call("unknown", 3)
        if ignores_disabled_tools
        else AIMessage(content="Documentation unavailable")
    )
    graph, model = graph_for([call("unknown", i) for i in range(3)] + [final])
    state = invoke(graph, asynchronous)
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(results) == 2
    assert all("is not a valid tool" in m.text for m in results)
    assert not state["messages"][-1].tool_calls
    assert state["messages"][-1].text
    if not ignores_disabled_tools:
        assert state["messages"][-1].content == "Documentation unavailable"
    assert len(model.tool_bindings) == 3


@pytest.mark.parametrize("asynchronous", [False, True])
def test_distinct_failures_and_previous_turn_do_not_trigger_guard(asynchronous):
    history = [HumanMessage("Earlier request")]
    for i in range(2):
        history.extend(
            [
                call("unknown", f"old-{i}"),
                ToolMessage(
                    content="unknown is not a valid tool", tool_call_id=f"old-{i}"
                ),
            ]
        )
    history.extend(
        [
            AIMessage(content="Earlier answer"),
            HumanMessage("Find LangGraph documentation"),
        ]
    )
    graph, model = graph_for(
        [
            call("unknown", 0),
            call("unknown", 1, {"query": "different"}),
            call("another", 2),
            call("unknown", 3),
            AIMessage(content="Answer"),
        ]
    )
    state = invoke(graph, asynchronous, history)
    assert state["messages"][-1].content == "Answer"
    assert len(model.tool_bindings) == 5
    assert len([m for m in state["messages"] if isinstance(m, ToolMessage)]) == 6


def test_repair_precedes_model_fallback():
    tree = ast.parse(Path("agent.py").read_text())
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "docs_agent_middleware"
            for t in node.targets
        )
    )
    names = [
        node.func.id if isinstance(node, ast.Call) else node.id
        for node in assignment.value.elts
    ]
    assert (
        names.index("ToolNameRepairMiddleware")
        < names.index("ResearchBudgetMiddleware")
        < names.index("model_fallback_middleware")
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("batches", [0, 3, 4, 5])
@pytest.mark.parametrize("block_system", [False, True])
def test_research_budget_preserves_tools_until_limit(
    asynchronous, batches, block_system
):
    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain_core.messages import SystemMessage

    from src.middleware.tool_name_repair_middleware import ResearchBudgetMiddleware

    messages = [HumanMessage("Earlier")]
    messages.extend(call(DOCS, f"old-{i}") for i in range(5))
    messages.append(HumanMessage("Current"))
    for i in range(batches):
        batch = call(DOCS, i)
        batch.tool_calls.append({**batch.tool_calls[0], "id": f"parallel-{i}"})
        messages.extend([batch, AIMessage("Progress")])
    system = [{"type": "text", "text": "Original"}] if block_system else "Original"
    tools = [{"name": DOCS}]
    request = ModelRequest(
        model=RecordingModel(responses=[]),
        messages=messages,
        tools=tools,
        tool_choice="auto",
        system_message=SystemMessage(system),
    )
    answer = AIMessage("Grounded answer")

    def handler(current):
        if batches < 4:
            assert current is request
            assert current.tools == tools
            assert current.tool_choice == "auto"
        else:
            assert current.tools == []
            assert current.tool_choice is None
            assert "Original" in current.system_message.text
            assert "gathered results" in current.system_message.text
            assert current.messages == messages
        return ModelResponse(result=[answer])

    async def ahandler(current):
        return handler(current)

    middleware = ResearchBudgetMiddleware()
    response = (
        asyncio.run(middleware.awrap_model_call(request, ahandler))
        if asynchronous
        else middleware.wrap_model_call(request, handler)
    )
    assert response.result == [answer]
    assert request.tools == tools
    assert request.tool_choice == "auto"
    assert request.system_message.content == system


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ignores_disabled_tools", [False, True])
@pytest.mark.parametrize("summarize", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_research_budget_finishes_without_a_fifth_batch(
    asynchronous, ignores_disabled_tools, summarize, fallback
):
    from langchain_core.runnables import RunnableLambda

    from src.middleware.model_fallback_middleware import (
        RepairingModelFallbackMiddleware,
    )
    from src.middleware.summarization_middleware import CustomSummarizationMiddleware
    from src.middleware.tool_name_repair_middleware import ResearchBudgetMiddleware

    executed = []
    summaries = []

    def read(query: str) -> str:
        executed.append(query)
        return "LangGraph documentation"

    def summary(value):
        summaries.append(value)
        return AIMessage("Previous conversation")

    final = call(DOCS, 4) if ignores_disabled_tools else AIMessage("Grounded answer")
    responses = []
    for i in range(4):
        batch = call(DOCS, i)
        batch.tool_calls.append({**batch.tool_calls[0], "id": f"parallel-{i}"})
        responses.append(batch)
    model = RecordingModel(responses=[*responses, final])
    middleware = []
    if summarize:
        middleware.append(
            CustomSummarizationMiddleware(
                model=model,
                summary_model=RunnableLambda(summary),
                trigger=("messages", 2),
                keep=("messages", 1),
            )
        )
    middleware.extend([ToolNameRepairMiddleware(), ResearchBudgetMiddleware()])
    if fallback:

        class UnavailableModel(RecordingModel):
            def _generate(self, *args, **kwargs):
                raise RuntimeError("Provider unavailable")

        middleware.append(RepairingModelFallbackMiddleware(model))
        model = UnavailableModel(responses=[])
    graph = create_agent(
        model=model,
        tools=[StructuredTool.from_function(read, name=DOCS, description="Read docs")],
        middleware=middleware,
    )
    history = [
        HumanMessage("Earlier"),
        AIMessage("Earlier answer"),
        HumanMessage("Find docs"),
    ]
    inputs = {"messages": history}
    state = (
        asyncio.run(graph.ainvoke(inputs, {"recursion_limit": 30}))
        if asynchronous
        else graph.invoke(inputs, {"recursion_limit": 30})
    )
    assert len(executed) == 8
    assert len([m for m in state["messages"] if isinstance(m, ToolMessage)]) == 8
    answer = state["messages"][-1]
    assert isinstance(answer, AIMessage)
    assert not answer.tool_calls
    assert not answer.invalid_tool_calls
    assert answer.text == (
        "The available documentation is insufficient to answer this question."
        if ignores_disabled_tools
        else "Grounded answer"
    )
    if summarize:
        assert summaries
        assert any("summary of the conversation" in m.text for m in state["messages"])
        assert all("Find docs" not in str(value) for value in summaries)
