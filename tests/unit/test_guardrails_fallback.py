"""Tests for guardrails model fallback behavior."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime
from openai import AuthenticationError, PermissionDeniedError

os.environ["USE_LOCAL_PROMPTS"] = "1"

from src.middleware import guardrails_middleware as guardrails_module
from src.middleware.guardrails_middleware import (
    GuardrailsClassificationError,
    GuardrailsMiddleware,
)


class FakeStructuredModel:
    """Fake structured model that returns or raises queued outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def with_structured_output(self, schema):  # noqa: ARG002
        return self

    async def ainvoke(self, prompt, config=None):  # noqa: ARG002
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _middleware_with_models(
    *models: tuple[str, FakeStructuredModel],
) -> GuardrailsMiddleware:
    middleware = GuardrailsMiddleware.__new__(GuardrailsMiddleware)
    middleware.classifier_llms = list(models)
    middleware.block_off_topic = True
    return middleware


def test_guardrails_falls_back_after_primary_retries(monkeypatch):
    """The fallback model should get its own retry budget after primary fails."""
    monkeypatch.setattr(guardrails_module, "GUARDRAILS_MAX_RETRIES", 1)

    primary = FakeStructuredModel(
        [RuntimeError("primary down"), RuntimeError("still down")]
    )
    fallback = FakeStructuredModel(
        [{"decision": "ALLOWED", "explanation": "LangChain-related question."}]
    )
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))

    result = asyncio.run(
        middleware._classify_query([HumanMessage(content="How do agents work?")])
    )

    assert result["decision"] == "ALLOWED"
    assert primary.calls == 2
    assert fallback.calls == 1


def test_guardrails_raises_after_all_models_exhaust_retries(monkeypatch):
    """Guardrails should fail only after every model exhausts retries."""
    monkeypatch.setattr(guardrails_module, "GUARDRAILS_MAX_RETRIES", 1)

    primary = FakeStructuredModel(
        [RuntimeError("primary down"), RuntimeError("still down")]
    )
    fallback = FakeStructuredModel(
        [RuntimeError("fallback down"), RuntimeError("fallback still down")]
    )
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))

    with pytest.raises(GuardrailsClassificationError):
        asyncio.run(
            middleware._classify_query([HumanMessage(content="How do agents work?")])
        )

    assert primary.calls == 2
    assert fallback.calls == 2


@pytest.mark.parametrize(
    ("error_type", "status", "message"),
    [
        (AuthenticationError, 401, "invalid credential"),
        (PermissionDeniedError, 403, "permission denied"),
        (httpx.HTTPStatusError, 401, "unauthorized"),
        (httpx.HTTPStatusError, 403, "forbidden"),
        (ValueError, 400, "API_KEY_INVALID"),
    ],
)
def test_guardrails_auth_failures_skip_primary_retries(error_type, status, message):
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(status, request=request)
    if error_type is httpx.HTTPStatusError:
        error = error_type(message, request=request, response=response)
    elif error_type is ValueError:
        error = error_type(message)
    else:
        error = error_type(message, response=response, body=None)

    primary = FakeStructuredModel([error, {"decision": "BLOCKED"}])
    fallback = FakeStructuredModel([{"decision": "ALLOWED"}])
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))

    result = asyncio.run(middleware._classify_query([HumanMessage(content="question")]))

    assert result["decision"] == "ALLOWED"
    assert primary.calls == fallback.calls == 1


def test_guardrails_deadline_is_shared_across_models(monkeypatch):
    monkeypatch.setattr(
        guardrails_module, "GUARDRAILS_CLASSIFICATION_DEADLINE_SECONDS", 0.2
    )
    monkeypatch.setattr(guardrails_module, "GUARDRAILS_MAX_RETRIES", 0)
    started = []

    class SlowModel:
        def __init__(self, delay):
            self.delay = delay

        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, prompt, config=None):
            started.append(self)
            await asyncio.sleep(self.delay)
            raise RuntimeError("unavailable")

    primary = SlowModel(0.1)
    fallback = SlowModel(0.15)
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))

    with pytest.raises(
        GuardrailsClassificationError, match="deadline expired"
    ) as error:
        asyncio.run(middleware._classify_query([HumanMessage(content="question")]))

    assert isinstance(error.value.__cause__, TimeoutError)
    assert started == [primary, fallback]


def test_guardrails_hanging_classifier_expires_without_retrying(monkeypatch):
    monkeypatch.setattr(
        guardrails_module, "GUARDRAILS_CLASSIFICATION_DEADLINE_SECONDS", 0.02
    )
    started = []

    class HangingModel:
        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, prompt, config=None):
            started.append(self)
            await asyncio.Future()

    primary = HangingModel()
    middleware = _middleware_with_models(
        ("primary", primary), ("fallback", HangingModel())
    )

    async def classify():
        return await asyncio.wait_for(
            middleware._classify_query([HumanMessage(content="question")]), timeout=1
        )

    with pytest.raises(GuardrailsClassificationError, match="deadline expired"):
        asyncio.run(classify())

    assert started == [primary]


def test_configured_classifiers_disable_provider_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    middleware = GuardrailsMiddleware(
        model="openai:gpt-5.4-nano", fallback_model="google_genai:gemini-3.5-flash-lite"
    )

    (_, openai), (_, google) = middleware.classifier_llms
    assert openai.root_async_client.max_retries == 0
    assert google.max_retries == 1


@pytest.mark.parametrize("decision", ["ALLOW", "ALLOWED", " allow ", " allowed "])
def test_guardrails_allowed_decisions_continue_and_record_metadata(
    monkeypatch, decision
):
    model = FakeStructuredModel([{"decision": decision}])
    middleware = _middleware_with_models(("primary", model))
    run_tree = SimpleNamespace(metadata={})
    monkeypatch.setattr(guardrails_module.ls, "get_current_run_tree", lambda: run_tree)
    monkeypatch.setattr(guardrails_module, "ALLOWED_SAMPLE_RATE", 0)
    rejection = AsyncMock()
    monkeypatch.setattr(middleware, "_generate_rejection_message", rejection)

    result = asyncio.run(
        middleware.abefore_agent(
            {"messages": [HumanMessage(content="How do agents work?")]},
            Runtime(context=None),
        )
    )

    assert result is None
    assert run_tree.metadata["guardrails_result"] == "ALLOWED"
    assert run_tree.metadata["guardrails_explanation"] == ""
    rejection.assert_not_awaited()


@pytest.mark.parametrize("decision", ["BLOCK", "BLOCKED", " block ", " blocked "])
def test_guardrails_blocked_decisions_reject_and_record_metadata(monkeypatch, decision):
    model = FakeStructuredModel([{"decision": decision, "explanation": "Off topic."}])
    middleware = _middleware_with_models(("primary", model))
    run_tree = SimpleNamespace(metadata={})
    monkeypatch.setattr(guardrails_module.ls, "get_current_run_tree", lambda: run_tree)
    monkeypatch.setattr(middleware, "_add_to_dataset", AsyncMock())
    rejection = AIMessage(content="Please ask about LangChain.")
    monkeypatch.setattr(
        middleware, "_generate_rejection_message", AsyncMock(return_value=rejection)
    )

    result = asyncio.run(
        middleware.abefore_agent(
            {"messages": [HumanMessage(content="Write a novel.")]},
            Runtime(context=None),
        )
    )

    assert result == {
        "messages": [rejection],
        "off_topic_query": True,
        "jump_to": "end",
    }
    assert run_tree.metadata["guardrails_result"] == "BLOCKED"
    assert run_tree.metadata["guardrails_explanation"] == "Off topic."


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"decision": None},
        {"decision": 1},
        {"decision": ""},
        {"decision": "UNKNOWN"},
        {"decision": "ALLOW THIS"},
        {"decision": "BLOCK THIS"},
    ],
)
def test_invalid_guardrails_decisions_retry_then_fall_back(monkeypatch, invalid):
    monkeypatch.setattr(guardrails_module, "GUARDRAILS_MAX_RETRIES", 1)
    primary = FakeStructuredModel([invalid, invalid])
    fallback = FakeStructuredModel([invalid, {"decision": "ALLOW"}])
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))

    result = asyncio.run(
        middleware._classify_query([HumanMessage(content="How do agents work?")])
    )

    assert result == {"decision": "ALLOWED", "explanation": ""}
    assert primary.calls == 2
    assert fallback.calls == 2


def test_invalid_guardrails_decisions_exhaust_classification(monkeypatch):
    monkeypatch.setattr(guardrails_module, "GUARDRAILS_MAX_RETRIES", 1)
    primary = FakeStructuredModel([{"decision": "UNKNOWN"}] * 2)
    fallback = FakeStructuredModel([{"decision": "UNKNOWN"}] * 2)
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))

    with pytest.raises(
        GuardrailsClassificationError, match="All classifier models failed"
    ):
        asyncio.run(
            middleware._classify_query([HumanMessage(content="How do agents work?")])
        )


def test_guardrails_excludes_summary_from_previous_questions():
    class ContextModel:
        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, prompt, config=None):
            content = prompt[-1].content
            assert "Previous questions in this conversation:" in content
            assert "How do agents work?" in content
            assert "Current User Goal" not in content
            return {"decision": "ALLOWED", "explanation": "Follow-up question."}

    middleware = _middleware_with_models(("primary", ContextModel()))
    result = asyncio.run(
        middleware._classify_query(
            [
                HumanMessage(
                    content="Current User Goal: learn about agents",
                    additional_kwargs={"lc_source": "summarization"},
                ),
                HumanMessage(content="How do agents work?"),
                HumanMessage(content="And how do I stream them?"),
            ]
        )
    )

    assert result["decision"] == "ALLOWED"


def test_guardrails_does_not_classify_summary_as_current_query():
    middleware = _middleware_with_models()

    result = asyncio.run(
        middleware._classify_query(
            [
                HumanMessage(
                    content="Current User Goal: learn about agents",
                    additional_kwargs={"lc_source": "summarization"},
                )
            ]
        )
    )

    assert result["decision"] == "ALLOWED"
