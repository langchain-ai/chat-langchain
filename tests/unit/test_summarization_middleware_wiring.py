"""Tests for summarization middleware retry/fallback wiring."""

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


def test_entrypoint_revises_invalid_persistence_examples():
    import asyncio
    from pathlib import Path

    from langchain.agents.factory import _chain_async_model_call_handlers
    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain.chat_models import init_chat_model
    from langchain_core.messages import AIMessage

    from agent import agent, docs_agent_middleware
    from src.middleware.persistence_validation_middleware import (
        PersistenceValidationMiddleware,
    )

    chain = _chain_async_model_call_handlers(
        [
            middleware.awrap_model_call
            for middleware in docs_agent_middleware
            if isinstance(middleware, PersistenceValidationMiddleware)
        ]
    )
    request = ModelRequest(model=init_chat_model(agent.config["model"]), messages=[])
    valid = (
        "~~~python\n"
        "manager = AsyncPostgresSaver.from_conn_string(uri)\n"
        "async with manager as saver:\n"
        "    graph = builder.compile(checkpointer=saver)\n"
        "    await graph.ainvoke(data)\n"
        "~~~"
    )
    invalid_examples = [
        "saver = PostgresSaver.from_conn_string(uri)\ngraph = builder.compile(checkpointer=saver)",
        "graph = create_agent(model, store=AsyncPostgresStore.from_conn_string(uri))",
        "with AsyncSqliteSaver.from_conn_string(uri) as saver:\n    saver.setup()",
        "with PostgresSaver.from_conn_string(uri) as saver, PostgresStore.from_conn_string(uri) as store:\n"
        "    graph = create_agent(model, checkpointer=saver, store=store)\n"
        "    await graph.ainvoke(data)",
        "async with AsyncSqliteSaver.from_conn_string(uri) as saver:\n"
        "    builder.compile(checkpointer=saver).stream(data)",
    ]

    async def run(*answers):
        remaining = iter(answers)

        async def handler(request):
            return ModelResponse(result=[AIMessage(content=next(remaining))])

        result = await chain(request, handler)
        return result.model_response.result[-1].text

    for code in invalid_examples:
        invalid = f"~~~python\n{code}\n~~~"
        assert asyncio.run(run(invalid, valid)) == valid
        fallback = asyncio.run(run(invalid, invalid))
        assert "yielded saver or store" in fallback
        assert "~~~" not in fallback
        counterexample = f"**Incorrect example**\n\n{invalid}"
        assert asyncio.run(run(counterexample)) == counterexample
    assert asyncio.run(run(valid)) == valid

    skill = Path("skills/checkpointer-recipes/SKILL.md").read_text(encoding="utf-8")
    for recipe in skill.split("`" * 3 + "python\n")[1:]:
        example = "~~~python\n" + recipe.split("`" * 3, 1)[0] + "~~~"
        assert asyncio.run(run(example)) == example
