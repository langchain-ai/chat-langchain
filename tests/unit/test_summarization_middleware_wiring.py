"""Tests for summarization middleware retry/fallback wiring."""

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from src.agent import config
from src.middleware.summarization_middleware import CustomSummarizationMiddleware
from src.prompts.context_summary_prompt import context_summary_prompt


def test_summarization_middleware_uses_retrying_fallback_model():
    """Summarization should use the default model plus shared retry/fallback policy."""
    assert [model.id for model in config.FALLBACK_MODELS] == [
        "openai:gpt-5.4-nano",
        "anthropic:claude-haiku-4-5-20251001",
    ]

    middleware = CustomSummarizationMiddleware(
        model=config.DEFAULT_MODEL.id,
        summary_model=config.summarization_model,
        trigger=("tokens", 130_000),
        keep=("tokens", 30_000),
        summary_prompt=context_summary_prompt,
        trim_tokens_to_summarize=None,
    )

    summary_model = middleware.summary_model
    summary_primary = getattr(summary_model, "runnable", None)
    summary_fallbacks = getattr(summary_model, "fallbacks", [])

    assert middleware.model.model == "gemini-3.5-flash-lite"
    assert type(summary_model).__name__ == "RunnableWithFallbacks"
    assert getattr(summary_primary, "max_attempt_number") == config.MAX_RETRIES + 1
    assert len(summary_fallbacks) == len(config.FALLBACK_MODELS)
    assert all(
        getattr(fallback, "max_attempt_number") == config.MAX_RETRIES + 1
        for fallback in summary_fallbacks
    )


def _assert_model_limits(model):
    tokens = getattr(model, "max_output_tokens", None) or getattr(
        model, "max_tokens", None
    )
    timeout = (
        getattr(model, "timeout", None)
        or getattr(model, "request_timeout", None)
        or getattr(model, "default_request_timeout", None)
    )
    assert tokens == config.MODEL_MAX_TOKENS
    assert timeout == config.MODEL_REQUEST_TIMEOUT


def test_retrying_models_have_effective_limits():
    models = [config.default_model, *config.model_fallback_middleware.models]
    for model_config in [config.DEFAULT_MODEL, *config.FALLBACK_MODELS]:
        models.append(config._init_retrying_model(model_config.id).bound.first)
    for model in models:
        _assert_model_limits(model)


def test_entrypoint_primary_has_effective_limits():
    import asyncio

    from langchain.agents.factory import _chain_async_model_call_handlers
    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain.chat_models import init_chat_model
    from langchain_core.messages import AIMessage

    from agent import agent, docs_agent_middleware
    from src.middleware.model_fallback_middleware import (
        RepairingModelFallbackMiddleware,
    )
    from src.middleware.retry_middleware import ModelRetryMiddleware

    model_id = agent.config["model"]
    assert model_id == "google_genai:gemini-3.5-flash-lite"
    request = ModelRequest(model=init_chat_model(model_id), messages=[])
    chain = _chain_async_model_call_handlers(
        [
            m.awrap_model_call
            for m in docs_agent_middleware
            if isinstance(m, (RepairingModelFallbackMiddleware, ModelRetryMiddleware))
        ]
    )

    async def handler(request):
        _assert_model_limits(request.model)
        return ModelResponse(result=[AIMessage(content="Answer")])

    result = asyncio.run(chain(request, handler))
    assert result.model_response.result[-1].content == "Answer"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_summary_compacts_tool_results_without_changing_history(
    asynchronous, monkeypatch
):
    tool_name = "langchainDocs_query_docs_filesystem_docs_by_lang_chain"
    command = "cat /docs/tracing.md"
    excerpt = "Documentation " * 20
    long_result = (excerpt + "omitted " * 1250)[:10_000]
    messages = [
        HumanMessage(content="First request"),
        HumanMessage(content="Follow-up question"),
        AIMessage(
            content="I'll look up the documentation.",
            tool_calls=[
                {"id": "short", "name": "search", "args": {"query": "other"}},
                {
                    "id": "long",
                    "name": tool_name,
                    "args": {"command": command, "path": "/" + "p" * 1000},
                },
            ],
        ),
        ToolMessage(content=long_result, name=tool_name, tool_call_id="long"),
        ToolMessage(content="Short result", name="search", tool_call_id="short"),
    ]
    originals = [message.model_copy(deep=True) for message in messages]
    prompts = []

    def summarize(prompt):
        prompts.append(prompt)
        return AIMessage(content="Product summary")

    middleware = CustomSummarizationMiddleware(
        model=FakeMessagesListChatModel(responses=[]),
        summary_model=RunnableLambda(summarize),
        summary_prompt="{messages}",
        trim_tokens_to_summarize=None,
    )
    monkeypatch.setattr(
        middleware, "_trim_messages_for_summary", lambda items: items[1:]
    )

    result = (
        asyncio.run(middleware._acreate_summary(messages))
        if asynchronous
        else middleware._create_summary(messages)
    )

    assert result == "Product summary"
    (prompt,) = prompts
    assert prompt.startswith("Human: First request\nHuman: Follow-up question\n")
    assert "AI: I'll look up the documentation." in prompt
    marker = "[tool result truncated for summary; re-fetch if needed] "
    stub = prompt.split("Tool: " + marker, 1)[1].split("\nTool: Short result", 1)[0]
    assert len(marker + stub) <= 500
    assert stub.startswith(f"{tool_name} command={command} path=/")
    assert stub.endswith("\n" + long_result[:300])
    assert prompt.endswith("Tool: Short result")
    assert messages == originals
