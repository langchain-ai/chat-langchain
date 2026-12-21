"""Training opt-out questions get the FAQ answer, not a model-written policy claim."""

import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.middleware.legal_handoff_middleware import (
    LEGAL_HANDOFF_MESSAGE,
    TRAINING_FAQ_URL,
    TRAINING_OPTOUT_MESSAGE,
    LegalHandoffMiddleware,
    filter_legal_messages,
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
    msgs = [
        HumanMessage(content=f"{REAL[0]} How do I inspect a trace?"),
        AIMessage(content="x"),
        HumanMessage(content="what is LCEL?"),
    ]
    filtered = filter_legal_messages(msgs)
    assert filtered[0].content == (
        "[Training opt-out question answered from the FAQ.]\nHow do I inspect a trace?"
    )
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


@pytest.mark.parametrize(
    "document",
    [
        "---\nname: trace-helper\ndescription: Diagnose missing spans\n---\n\n"
        "# Trace helper\n\nOpt out of training on customer data.\nReview contract terms.",
        "```markdown\n# Trace helper\nOpt out of model training.\nReview contract terms.\n```",
    ],
)
def test_pasted_document_does_not_trigger_a_handoff(document):
    query = f"Why isn't my LangGraph skill picked up?\n{document}"
    message = HumanMessage(content=query)
    assert LegalHandoffMiddleware().before_agent({"messages": [message]}, None) is None
    messages = [
        message,
        AIMessage(content="Check the skill path."),
        HumanMessage(content="Where?"),
    ]
    assert filter_legal_messages(messages)[0].content == query


@pytest.mark.parametrize(
    "request_text, answer, placeholder",
    [
        (
            REAL[0],
            TRAINING_OPTOUT_MESSAGE,
            "[Training opt-out question answered from the FAQ.]",
        ),
        (
            "Can you sign our SCCs?",
            LEGAL_HANDOFF_MESSAGE,
            "[Legal question referred to support.]",
        ),
    ],
)
def test_handoff_filters_request_but_preserves_paste(request_text, answer, placeholder):
    document = "---\nname: example\n---\n\n# Example\n\nSample documentation."
    message = HumanMessage(content=f"{request_text}\n\n{document}")
    result = LegalHandoffMiddleware().before_agent({"messages": [message]}, None)
    assert result["jump_to"] == "end"
    assert result["messages"][0].content.endswith(answer)
    assert filter_legal_messages([message])[0].content == f"{placeholder}\n\n{document}"
