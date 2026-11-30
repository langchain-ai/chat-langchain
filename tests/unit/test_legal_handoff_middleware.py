"""Tests for the legal and contract question handoff."""

import langsmith as ls
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent import docs_agent_middleware
from src.middleware.guardrails_middleware import GuardrailsMiddleware
from src.middleware.legal_handoff_middleware import (
    LEGAL_HANDOFF_MESSAGE,
    SUPPORT_TICKET_ARTICLE_URL,
    LegalHandoffMiddleware,
    is_legal_question,
)


@pytest.mark.parametrize(
    "query",
    [
        # Pylon #32321 / #30996 shapes
        "Does your DPA cover health data for our patients?",
        "Does your DPA cover health data?",
        "Can you sign our SCCs?",
        "can you sign our sccs?",
        "Do you offer a data processing agreement?",
        "Do you offer data processing terms?",
        "Do you offer a business associate addendum?",
        "What is protected health information?",
        "Do you offer a master subscription agreement?",
        "Do you offer a master services agreement?",
        "What indemnification do you offer?",
        "What are your liability caps?",
        "Can our counsel review the order form?",
        "Are our redlines covered?",
        "We sent an amendment to the DPA, does it align with your legal review process?",
        "Can you sign a BAA with us on the Plus plan?",
        "Are SCCs included for GDPR data transfers?",
        "Is LangSmith HIPAA compliant?",
        "Does the data processing addendum cover sub-processors?",
        "We need standard contractual clauses for our vendor review",
        "Can our lawyer redline the MSA?",
        "What is the limitation of liability in our order form?",
        "Will you accept our contract amendments?",
        "Can we negotiate the agreement terms?",
    ],
)
def test_legal_questions_are_detected(query):
    assert is_legal_question(query)
    result = LegalHandoffMiddleware().before_agent(
        {"messages": [HumanMessage(content=query)]}, runtime=None
    )
    assert result["jump_to"] == "end"
    assert result["legal_handoff"] is True
    assert result["messages"][-1].content.endswith(LEGAL_HANDOFF_MESSAGE)
    assert "Legal questions identified:" in result["messages"][-1].content


@pytest.mark.parametrize(
    "query",
    [
        "How do I detect cycles in a graph using strongly connected components (SCCs)?",
        "How do I collect customer order forms as JSON in LangGraph and pause with interrupt()?",
        "How do I process health data in a LangGraph node?",
        "How do I parse DPAs, BAAs, and MSAs in a document pipeline?",
        "How do I display redlines in a text editor?",
        "How do I parse SCCs in a legally_named field?",
        "How do I define an API contract for my LangGraph tool?",
        "What is a data contract in LangSmith datasets?",
        "How do I sign the webhook request payload?",
        "How do I add a health check to my deployment?",
        "How much does the Plus plan cost per seat?",
        "How do I set data retention for traces?",
    ],
)
def test_technical_questions_are_not_detected(query):
    assert not is_legal_question(query)
    for content in [query, [{"type": "text", "text": query}]]:
        assert (
            LegalHandoffMiddleware().before_agent(
                {"messages": [HumanMessage(content=content)]}, runtime=None
            )
            is None
        )


def test_handoff_ends_run_with_fixed_message():
    middleware = LegalHandoffMiddleware()
    state = {"messages": [HumanMessage(content="Does the DPA cover health data?")]}

    result = middleware.before_agent(state, runtime=None)

    assert result["jump_to"] == "end"
    assert result["legal_handoff"] is True
    assert result["messages"][-1].content.endswith(LEGAL_HANDOFF_MESSAGE)
    assert "Legal questions identified:" in result["messages"][-1].content


def test_handoff_reads_text_blocks_in_multimodal_content():
    middleware = LegalHandoffMiddleware()
    state = {
        "messages": [
            HumanMessage(
                content=[
                    {"type": "text", "text": "Can you sign this BAA?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                ]
            )
        ]
    }

    result = middleware.before_agent(state, runtime=None)

    assert result["jump_to"] == "end"


def test_handoff_ignores_technical_questions():
    middleware = LegalHandoffMiddleware()
    state = {"messages": [HumanMessage(content="How do I stream from a subgraph?")]}

    assert middleware.before_agent(state, runtime=None) is None


def test_handoff_runs_before_guardrails():
    types = [type(m) for m in docs_agent_middleware]
    assert types.index(LegalHandoffMiddleware) < types.index(GuardrailsMiddleware)


def test_handoff_points_to_ticket_path_without_promising_follow_up():
    # Portal chats are unmonitored, so a follow-up only happens once the user
    # opens a ticket themselves.
    assert "Contact support" in LEGAL_HANDOFF_MESSAGE
    assert SUPPORT_TICKET_ARTICLE_URL in LEGAL_HANDOFF_MESSAGE
    assert "follow up" not in LEGAL_HANDOFF_MESSAGE.lower()


@pytest.mark.parametrize(
    "query, term", [("Can you sign our SCCs?", "SCCs"), ("HIPAA", "HIPAA")]
)
def test_handoff_records_triggering_term(query, term):
    with ls.tracing_context(enabled="local"), ls.trace("legal-handoff-test") as run:
        LegalHandoffMiddleware().before_agent(
            {"messages": [HumanMessage(content=query)]}, runtime=None
        )
        assert run.metadata["legal_handoff"] is True
        assert run.metadata["legal_handoff_term"] == term


def test_handoff_only_uses_latest_human_message():
    state = {
        "messages": [
            HumanMessage(content="Can you sign our SCCs?"),
            AIMessage(content=LEGAL_HANDOFF_MESSAGE),
            HumanMessage(content="How do I compute SCCs in a graph?"),
        ]
    }
    result = LegalHandoffMiddleware().before_agent(state, runtime=None)
    assert "jump_to" not in result
    assert result["legal_handoff_items"] == []
    assert result["messages"][0].content == "[Legal question referred to support.]"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_mixed_questionnaire_answers_safe_items_and_resets(asynchronous):
    import asyncio

    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langgraph.checkpoint.memory import InMemorySaver

    safe = [f"{i}. How do I use LangSmith feature {i}?" for i in range(1, 10)]
    legal = "10. Does your standard DPA cover health data?\n    Including our patient records."
    query = "\n".join([*safe, legal])
    seen = []

    class Observe(AgentMiddleware):
        def before_agent(self, state, runtime):
            text = "\n".join(str(m.content) for m in state["messages"])
            assert legal not in text
            assert "patient records" not in text
            for item in safe:
                assert item in text
            seen.append(text)

        async def abefore_agent(self, state, runtime):
            return self.before_agent(state, runtime)

    class ModelObserver(BaseCallbackHandler):
        raise_error = True

        def on_chat_model_start(self, serialized, messages, **kwargs):
            text = "\n".join(str(m.content) for m in messages[0])
            assert legal not in text
            assert "patient records" not in text
            assert all(item in text for item in safe)
            seen.append("model")

    middleware = LegalHandoffMiddleware()
    graph = create_agent(
        FakeMessagesListChatModel(
            responses=[
                AIMessage(content="LangSmith product answers."),
                AIMessage(content="LangSmith product answers."),
            ]
        ),
        middleware=[middleware, Observe()],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "mixed"}, "callbacks": [ModelObserver()]}

    def invoke(messages):
        if asynchronous:
            return asyncio.run(graph.ainvoke({"messages": messages}, config))
        return graph.invoke({"messages": messages}, config)

    result = invoke([HumanMessage(content=query), HumanMessage(content=query)])
    assert "model" in seen
    answer = result["messages"][-1].content
    assert answer.startswith("LangSmith product answers.")
    assert "item 10 (DPA)" in answer
    assert answer.count(SUPPORT_TICKET_ARTICLE_URL) == 1
    assert result["legal_handoff_items"] == [legal]
    assert middleware.after_agent(result, None) is None
    result = invoke([HumanMessage(content="How do I stream LangSmith results?")])
    assert result["messages"][-1].content == "LangSmith product answers."
    assert result["legal_handoff_items"] == []


@pytest.mark.parametrize(
    "query, excluded",
    [
        ("How do I trace? Does the DPA cover us? Can you sign our SCCs?", 2),
        ("How do I trace?\nDoes the DPA cover us?\nCan you sign our SCCs?", 2),
        ("1. How do I trace?\n2. Does the DPA\n   cover us?\n3. HIPAA?", 2),
    ],
)
def test_multiple_legal_items_are_removed(query, excluded):
    result = LegalHandoffMiddleware().before_agent(
        {"messages": [HumanMessage(content=query, id="request")]}, None
    )
    assert "jump_to" not in result
    assert len(result["legal_handoff_items"]) == excluded
    assert "How do I trace?" in result["messages"][0].content
    assert "DPA" not in result["messages"][0].content
    assert "SCCs" not in result["messages"][0].content
    assert "HIPAA" not in result["messages"][0].content


def test_ambiguous_terms_do_not_borrow_context_from_other_items():
    query = "1. How do I parse DPAs in LangGraph?\n2. What does tracing cover?"
    assert (
        LegalHandoffMiddleware().before_agent(
            {"messages": [HumanMessage(content=query)]}, None
        )
        is None
    )


@pytest.mark.asyncio
async def test_async_legal_only_never_invokes_model():
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )

    graph = create_agent(
        FakeMessagesListChatModel(responses=[]), middleware=[LegalHandoffMiddleware()]
    )
    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="Does your standard DPA cover health data?")
            ]
        }
    )
    assert result["legal_handoff"]
    assert "DPA" in result["messages"][-1].content
    assert SUPPORT_TICKET_ARTICLE_URL in result["messages"][-1].content


def test_mixed_text_blocks_keep_non_text_content():
    image = {"type": "image_url", "image_url": {"url": "https://example.com/trace.png"}}
    result = LegalHandoffMiddleware().before_agent(
        {
            "messages": [
                HumanMessage(
                    content=[
                        {"type": "text", "text": "1. How do I debug this trace?"},
                        {"type": "text", "text": "2. Does the DPA cover health data?"},
                        image,
                    ]
                )
            ]
        },
        None,
    )
    assert "jump_to" not in result
    assert result["messages"][0].content == [
        {"type": "text", "text": "1. How do I debug this trace?"},
        image,
    ]
