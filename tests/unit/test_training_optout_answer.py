"""Training opt-out questions get the FAQ answer, not a model-written policy claim."""

import time
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.middleware.legal_handoff_middleware import (
    TRAINING_FAQ_URL,
    TRAINING_OPTOUT_MESSAGE,
    LegalHandoffMiddleware,
    filter_legal_messages,
    is_training_optout_question,
)
from src.tools import pricing_tools

REAL = [
    "How does a Standard (non-enterprise) user opt-out of LangSmith training on trace data?",
    "Section 4.2 of the Standard Terms of Service says Customers can opt-out. Is this a lie?",
    "I want to make sure that our data is not sent to langsmith for training after 12/1",
    "How do I opt out from train on my data",
    "Where to opt out from training on our data",
    "I cannot find the setting to disable using our data for model training in LangSmith",
    "how opt out of \"train on my data\"",
    "What's the exact menu path and toggle label for opting my organization out of model training under the December 1 policy?",
    "how can I opt out https://support.langchain.com/articles/1355426865-faqs-tos-privacy-policy-dpa-update-effective-december-1-2026",
    "I received an email that says \"Starting December 1, 2026, you can opt out of having your data used to improve our products at any time in your Settings\".",
    "opt out data training",
    # Real prod asks the Dec 1 detector missed (no product/data word).
    "I want to opt out of model training",
    "I want to opt-out of model training",
    "I'd like to opt out of the model training.",
    "how do I opt out of training",
    # Real prod asks the Dec 2 detector missed (noun-first / "from training").
    "Contact support to open a ticket for disable production tracing and confirm training opt-out",
    "Opt out from training",
    "training opt out",
]

NOT_OPTOUT = [
    "How do I train a model on my data with LangChain?",
    "How do I fine-tune a model using my traces from LangSmith datasets?",
    "stop training early callback in langchain",
    "How can I use my data to train an embedding model?",
    "What settings should I use for training a classifier with LangSmith evals?",
    "How do I disable tracing in LangSmith?",
    "opt out of telemetry in langgraph cli",
    "I want to export our traces so they can be used to train our model",
    "disable training mode dropout in my langchain pipeline data",
    "Can I use LangSmith datasets to train my own model?",
    "How do I stop model training early when validation loss plateaus?",
    "model training tutorial with langchain embeddings",
]


@pytest.mark.parametrize("text", REAL)
def test_real_optout_questions_match(text):
    assert is_training_optout_question(text)


@pytest.mark.parametrize("text", NOT_OPTOUT)
def test_own_training_questions_do_not_match(text):
    assert not is_training_optout_question(text)


def test_answer_quotes_faq_and_never_denies_training():
    assert TRAINING_FAQ_URL in TRAINING_OPTOUT_MESSAGE
    assert "December 15, 2026" in TRAINING_OPTOUT_MESSAGE
    assert "support ticket" in TRAINING_OPTOUT_MESSAGE
    assert "does not use" not in TRAINING_OPTOUT_MESSAGE
    assert "doesn't train" not in TRAINING_OPTOUT_MESSAGE


def test_before_agent_ends_turn_with_faq_answer():
    out = LegalHandoffMiddleware().before_agent(
        {"messages": [HumanMessage(content=REAL[3])]}, None
    )
    assert out["jump_to"] == "end"
    assert out["messages"][0].content == TRAINING_OPTOUT_MESSAGE


def test_follow_up_turns_hide_optout_question_from_model():
    msgs = [HumanMessage(content=REAL[0]), AIMessage(content="x"), HumanMessage(content="what is LCEL?")]
    filtered = filter_legal_messages(msgs)
    assert "Standard (non-enterprise)" not in filtered[0].content
    assert filtered[2].content == "what is LCEL?"


def test_ordinary_question_untouched():
    assert LegalHandoffMiddleware().before_agent(
        {"messages": [HumanMessage(content="How do I add memory to a LangGraph agent?")]}, None
    ) is None


@pytest.mark.parametrize(
    "text",
    ["opt " * 20000, "train " * 20000, "opt out " * 10000 + "x", "data " + "training " * 12000, "a" * 50000],
)
def test_regex_is_fast_on_adversarial_input(text):
    start = time.perf_counter()
    is_training_optout_question(text)
    assert time.perf_counter() - start < 0.5


@pytest.mark.asyncio
async def test_pricing_tool_replaces_stale_training_faq_before_caching(monkeypatch):
    html = """
    <p>Enterprise plans are invoiced annually upfront.</p>
    <div>Will you train on the data that I send to LangSmith?</div>
    <p>No. LangSmith does not use your data to train models.</p>
    <div>What is a seat?</div>
    <p>A seat is a distinct user inside your organization.</p>
    """
    response = httpx.Response(
        200, text=html, request=httpx.Request("GET", pricing_tools.PRICING_URL)
    )

    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(side_effect=[response]))
    monkeypatch.setattr(pricing_tools, "_cached_text", None)
    monkeypatch.setattr(pricing_tools, "_cached_at", 0.0)

    result = await pricing_tools.fetch_langchain_pricing.ainvoke({})
    assert "does not use your data" not in result
    assert "LangSmith self-serve customer data" in result
    assert "Standard Terms unless the organization opts out" in result
    assert "Enterprise agreements are unchanged" in result
    assert TRAINING_FAQ_URL in result
    assert "Enterprise plans are invoiced annually upfront." in result
    assert "What is a seat?" in result
    assert "A seat is a distinct user inside your organization." in result
    assert await pricing_tools.fetch_langchain_pricing.ainvoke({}) == result
