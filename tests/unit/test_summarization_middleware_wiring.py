"""Tests for summarization middleware retry/fallback wiring."""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.runtime import Runtime

from src.agent import config
from src.middleware.summarization_middleware import CustomSummarizationMiddleware


def test_summarization_compacts_history_before_model(monkeypatch):
    from agent import docs_agent_middleware

    middleware = next(
        m for m in docs_agent_middleware if isinstance(m, CustomSummarizationMiddleware)
    )
    first, middle, latest = [
        HumanMessage(content=label + "x" * 64_000)
        for label in ("First request", "Earlier follow-up", "Latest request")
    ]

    def summarize(prompt):
        assert "First request" in prompt
        return AIMessage(content="Conversation summary")

    monkeypatch.setattr(middleware, "summary_model", RunnableLambda(summarize))

    async def compact(messages):
        return await middleware.abefore_model({"messages": messages}, Runtime())

    assert asyncio.run(compact([first, middle])) is None
    update = asyncio.run(compact([first, middle, latest]))
    assert update["messages"][-1] == latest
    assert "Conversation summary" in update["messages"][-2].content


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
    models = [
        config.default_model,
        *config.model_fallback_middleware.models,
        config.summarization_model.first,
    ]
    for model_config in [config.DEFAULT_MODEL, *config.FALLBACK_MODELS]:
        models.append(config._init_retrying_model(model_config.id).bound.first)
    for model in models:
        _assert_model_limits(model)


def test_entrypoint_primary_has_effective_limits():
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
