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

from src.middleware import guardrails_middleware as guardrails_module  # noqa: E402
from src.middleware.guardrails_middleware import (  # noqa: E402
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
    ("status", "error_type"), [(401, AuthenticationError), (403, PermissionDeniedError)]
)
def test_guardrails_bounds_fallback_until_auth_cooldown_expires(
    monkeypatch, status, error_type
):
    now = 100
    monkeypatch.setattr(
        guardrails_module, "time", SimpleNamespace(monotonic=lambda: now)
    )
    error = error_type(
        "Access rejected",
        response=httpx.Response(
            status, request=httpx.Request("POST", "https://example.com")
        ),
        body=None,
    )
    primary = FakeStructuredModel([error, {"decision": "ALLOWED"}])
    fallback = FakeStructuredModel([TimeoutError(), TimeoutError()])
    middleware = _middleware_with_models(("primary", primary), ("fallback", fallback))
    messages = [HumanMessage(content="How do agents work?")]

    for _ in range(2):
        with pytest.raises(GuardrailsClassificationError) as failure:
            asyncio.run(middleware._classify_query(messages))
        assert isinstance(failure.value.__cause__, TimeoutError)

    assert primary.calls == 1
    assert fallback.calls == 2

    now += guardrails_module._AUTH_COOLDOWN_SECONDS
    assert asyncio.run(middleware._classify_query(messages))["decision"] == "ALLOWED"
    assert primary.calls == 2
    assert fallback.calls == 2


def test_guardrails_all_failed_classification_allows_main_agent(monkeypatch, caplog):
    """If guardrails classification fully fails, the main agent should continue."""
    middleware = _middleware_with_models(
        ("primary", FakeStructuredModel([TimeoutError()] * 3))
    )
    run_tree = SimpleNamespace(metadata={})
    monkeypatch.setattr(guardrails_module.ls, "get_current_run_tree", lambda: run_tree)

    result = asyncio.run(
        middleware.abefore_agent(
            {"messages": [HumanMessage(content="How do agents work?")]},
            Runtime(context=None),
        )
    )

    assert result == {"off_topic_query": False}
    assert run_tree.metadata["guardrails_result"] == "FAILED_OPEN"
    assert run_tree.metadata["guardrails_failure_class"] == "TimeoutError"
    assert any(
        record.levelname == "ERROR"
        and record.message.startswith("Guardrails classification failed open")
        for record in caplog.records
    )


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

    with pytest.raises(GuardrailsClassificationError, match="Unrecognized"):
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
