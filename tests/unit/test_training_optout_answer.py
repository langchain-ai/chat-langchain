"""Training opt-out questions get the FAQ answer, not a model-written policy claim."""

import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.middleware.legal_handoff_middleware import (
    TRAINING_FAQ_URL,
    TRAINING_OPTOUT_MESSAGE,
    LegalHandoffMiddleware,
    filter_legal_messages,
    is_legal_question,
    is_training_optout_question,
)

REAL = [
    "How does a Standard (non-enterprise) user opt-out of LangSmith training on trace data?",
    "Section 4.2 of the Standard Terms of Service says Customers can opt-out. Is this a lie?",
    "I want to make sure that our data is not sent to langsmith for training after 12/1",
    "How do I opt out from train on my data",
    "Where to opt out from training on our data",
    "I cannot find the setting to disable using our data for model training in LangSmith",
    'how opt out of "train on my data"',
    "What's the exact menu path and toggle label for opting my organization out of model training under the December 1 policy?",
    "how can I opt out https://support.langchain.com/articles/1355426865-faqs-tos-privacy-policy-dpa-update-effective-december-1-2026",
    'I received an email that says "Starting December 1, 2026, you can opt out of having your data used to improve our products at any time in your Settings".',
    "opt out data training",
    "Can I opt out of the December 15 terms update?",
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


@pytest.mark.parametrize("text", REAL)
def test_before_agent_ends_turn_with_faq_answer(text):
    out = LegalHandoffMiddleware().before_agent(
        {"messages": [HumanMessage(content=text)]}, None
    )
    assert out["jump_to"] == "end"
    assert out["messages"][0].content == TRAINING_OPTOUT_MESSAGE


def test_follow_up_turns_hide_optout_question_from_model():
    msgs = [
        HumanMessage(content=REAL[0]),
        AIMessage(content="x"),
        HumanMessage(content="what is LCEL?"),
    ]
    filtered = filter_legal_messages(msgs)
    assert "Standard (non-enterprise)" not in filtered[0].content
    assert filtered[2].content == "what is LCEL?"


def test_ordinary_question_untouched():
    assert (
        LegalHandoffMiddleware().before_agent(
            {
                "messages": [
                    HumanMessage(content="How do I add memory to a LangGraph agent?")
                ]
            },
            None,
        )
        is None
    )


SKILL = """---
name: policy-helper
description: Helps answer product policy questions.
---

# Policy helper

Explain the data processing agreement and training opt-out options.
"""


@pytest.mark.parametrize(
    "paste", [SKILL, f"```markdown\n{SKILL}```", f"~~~markdown\n{SKILL}~~~~"]
)
def test_pasted_skill_keeps_its_contents_on_follow_up(paste):
    text = f"This skill is not getting picked up. Why?\n\n{paste}"
    message = HumanMessage(content=text)
    assert not is_training_optout_question(text)
    assert not is_legal_question(text)
    assert LegalHandoffMiddleware().before_agent({"messages": [message]}, None) is None

    history = [
        message,
        AIMessage(content="Check the skills directory."),
        HumanMessage(content="Which path?"),
    ]
    assert filter_legal_messages(history)[0].content == text


@pytest.mark.parametrize(
    "question, answer",
    [
        ("How can I opt out of model training?", TRAINING_OPTOUT_MESSAGE),
        ("Can you sign our data processing agreement?", None),
    ],
)
def test_handoff_filters_only_the_question_and_keeps_the_skill(question, answer):
    technical = "Why is this skill not getting picked up?"
    paste = SKILL + "\n" + "Follow the instructions in this document.\n" * 120
    message = HumanMessage(
        content=f"{question} {technical}\nHere's the file:\n\n{paste}"
    )

    result = LegalHandoffMiddleware().before_agent({"messages": [message]}, None)
    if answer:
        assert result["jump_to"] == "end"
        assert result["messages"][0].content == answer
    else:
        assert "jump_to" not in result
        assert result["legal_handoff_items"] == [question]

    filtered = filter_legal_messages([message])
    assert question not in filtered[0].content
    assert technical in filtered[0].content
    assert "Here's the file:" in filtered[0].content
    assert paste in filtered[0].content
    assert filter_legal_messages(filtered)[0].content == filtered[0].content


def test_request_after_a_fenced_paste_still_gets_the_faq():
    paste = f"```markdown\n{SKILL}```"
    question = "Can I opt out from training?"
    message = HumanMessage(content=f"{paste}\n\n{question}")

    result = LegalHandoffMiddleware().before_agent({"messages": [message]}, None)
    assert result["messages"][0].content == TRAINING_OPTOUT_MESSAGE
    filtered = filter_legal_messages([message])[0].content
    assert question not in filtered
    assert paste in filtered


@pytest.mark.parametrize(
    "text",
    [
        "opt " * 20000,
        "train " * 20000,
        "opt out " * 10000 + "x",
        "data " + "training " * 12000,
        "a" * 50000,
    ],
)
def test_regex_is_fast_on_adversarial_input(text):
    start = time.perf_counter()
    is_training_optout_question(text)
    assert time.perf_counter() - start < 0.5
