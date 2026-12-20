"""Tests for ingress guards input caps and root-trace metadata helpers."""

from __future__ import annotations

import base64
import os
from io import BytesIO
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

os.environ["USE_LOCAL_PROMPTS"] = "1"

from src.middleware.ingress_guards_middleware import (
    MAX_MESSAGE_CHARS,
    IngressGuardsMiddleware,
)
from src.utils.trace_root_metadata import build_docs_agent_trace_metadata


def _image_url(data, mime="image/png"):
    return "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")


def _png():
    output = BytesIO()
    Image.new("RGB", (2, 2)).save(output, format="PNG")
    return output.getvalue()


def _corrupt_png():
    data = bytearray(_png())
    data[data.index(b"IDAT") + 4] ^= 0xFF
    return bytes(data)


def _image(url):
    return {"type": "image_url", "image_url": {"url": url}}


_OMITTED = {
    "type": "text",
    "text": "[Image omitted: invalid, unsupported, or too large.]",
}


def test_before_agent_truncates_oversized_human_message():
    middleware = IngressGuardsMiddleware()
    long_text = "x" * (MAX_MESSAGE_CHARS + 50)
    human = HumanMessage(content=long_text, id="h1")
    state = {"messages": [AIMessage(content="hi"), human]}

    update = middleware.before_agent(state, runtime=SimpleNamespace())

    assert update is not None
    assert update["messages"][0].id == "h1"
    assert len(update["messages"][0].content) == MAX_MESSAGE_CHARS


def test_before_agent_noop_when_under_cap():
    middleware = IngressGuardsMiddleware()
    state = {"messages": [HumanMessage(content="Hello", id="h1")]}

    assert middleware.before_agent(state, runtime=SimpleNamespace()) is None


def test_build_docs_agent_trace_metadata_includes_provenance_and_version(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_REVISION_ID", "rev-a")
    monkeypatch.setenv("LANGSMITH_HOST_REVISION_ID", "rev-b")
    monkeypatch.setattr(
        "src.utils.prompt_provenance._USE_LOCAL_PROMPTS",
        True,
    )

    metadata = build_docs_agent_trace_metadata()

    assert metadata["source_type"] == "Chat-LangChain"
    assert metadata["prompt_source"] == "local:instructions.md"
    assert (
        metadata["guardrails_prompt_source"]
        == "local:src/prompts/guardrails_prompts.py"
    )
    assert metadata["LANGSMITH_AGENT_VERSION"] == "rev-a"


def test_build_docs_agent_trace_metadata_falls_back_to_host_revision(monkeypatch):
    monkeypatch.delenv("LANGCHAIN_REVISION_ID", raising=False)
    monkeypatch.setenv("LANGSMITH_HOST_REVISION_ID", "host-rev")

    metadata = build_docs_agent_trace_metadata()
    assert metadata["LANGSMITH_AGENT_VERSION"] == "host-rev"


@pytest.fixture(params=["linked", "detached"])
def redaction_run(monkeypatch, request):
    from langsmith.run_trees import RunTree

    root = RunTree(name="root", extra={"metadata": {"existing": True}})

    class Client:
        def __init__(self):
            self.updates = []
            self.feedback = []
            self.fail_feedback = False

        def update_run(self, run_id, *, extra, end_time=None):
            from datetime import datetime, timezone

            self.updates.append((run_id, extra, end_time))
            assert run_id == root.id
            root.end_time = end_time or datetime.now(timezone.utc)
            root.metadata.update(extra["metadata"])

        def create_feedback(self, *, run_id, key, score):
            if self.fail_feedback:
                raise RuntimeError("Feedback unavailable")
            self.feedback.append((run_id, key, score))

    root.ls_client = Client()
    child = (
        SimpleNamespace(metadata={}, parent_run=root)
        if request.param == "linked"
        else root.create_child(name="ingress")
    )
    monkeypatch.setattr(
        "src.middleware.ingress_guards_middleware.ls.get_current_run_tree",
        lambda: child,
    )
    return SimpleNamespace(root=root, child=child, detached=request.param == "detached")


@pytest.fixture
def run_metadata(redaction_run):
    return (
        redaction_run.child.metadata
        if redaction_run.detached
        else redaction_run.root.metadata
    )


def test_redaction_keeps_root_open(redaction_run, run_metadata):
    root = redaction_run.root
    human = HumanMessage(content="LangChain with tvly-test123", id="h1")

    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )

    assert update["messages"][0].content == "LangChain with [REDACTED_SECRET]"
    assert root.end_time is None
    assert root.outputs == {}
    assert root.client.updates == []
    assert run_metadata["secret_redacted"] is True
    assert root.client.feedback == (
        [(root.id, "secret_redacted", 1)] if redaction_run.detached else []
    )


def test_redaction_feedback_failure_keeps_root_open(redaction_run, run_metadata):
    redaction_run.root.client.fail_feedback = True
    human = HumanMessage(content="tvly-test123")

    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )

    assert update["messages"][0].content == "[REDACTED_SECRET]"
    assert redaction_run.root.end_time is None
    assert redaction_run.root.outputs == {}
    assert redaction_run.root.client.updates == []
    assert redaction_run.root.client.feedback == []
    assert run_metadata["secret_redacted"] is True


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "https://example.com?api_key=tvly-test123&limit=2",
            "https://example.com?api_key=[REDACTED_SECRET]&limit=2",
        ),
        (
            'client = OpenAI(api_key="sk-test123")',
            "client = OpenAI(api_key=[REDACTED_SECRET])",
        ),
        *[
            (prefix + "test123", "[REDACTED_SECRET]")
            for prefix in (
                "sk-ant-",
                "tvly-",
                "AIza",
                "ghp_",
                "gho_",
                "xoxb-",
                "pk_live_",
                "lsv2_",
                "lcl_",
            )
        ],
        ('api_key="sk-proj-abcdef1234567890"', "api_key=[REDACTED_SECRET]"),
        ('secret="aB1_cD2-eF3.gH4+iJ5="', "secret=[REDACTED_SECRET]"),
        ("password='aB1_cD2-eF3.gH4+iJ5='", "password=[REDACTED_SECRET]"),
        (
            "LANGSMITH_API_KEY=lsv2_pt_abc123def456",
            "LANGSMITH_API_KEY=[REDACTED_SECRET]",
        ),
        ("Authorization: Bearer abc.def.ghi", "Authorization: [REDACTED_SECRET]"),
        ("Authorization: Bearer abc.def-123", "Authorization: [REDACTED_SECRET]"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signature", "[REDACTED_SECRET]"),
        *[
            (name + "=opaque1234567890x", name + "=[REDACTED_SECRET]")
            for name in (
                "key",
                "token",
                "apikey",
                "api_key",
                "tavilyApiKey",
                "LANGSMITH_API_KEY",
            )
        ],
    ],
)
def test_before_agent_redacts_credentials(text, expected, run_metadata):
    human = HumanMessage(content=text, id="h1")
    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )

    assert update["messages"][0].content == expected
    assert update["messages"][0].id == "h1"
    assert run_metadata == {"existing": True, "secret_redacted": True}


def test_before_agent_redacts_text_blocks_and_preserves_images(run_metadata):
    image = _image(_image_url(_png()))
    human = HumanMessage(
        content=[
            "tvly-test123",
            {"type": "text", "text": "sk-test123", "extra": "kept"},
            image,
        ],
        id="h1",
    )

    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )

    assert update["messages"][0].content == [
        "[REDACTED_SECRET]",
        {"type": "text", "text": "[REDACTED_SECRET]", "extra": "kept"},
        image,
    ]
    assert update["messages"][0].id == "h1"
    assert run_metadata["secret_redacted"] is True


@pytest.mark.parametrize(
    "block",
    [
        _image("https://example.invalid/picture.png"),
        {"type": "image", "url": "https://example.invalid/picture.png"},
        {"type": "input_image", "image_url": "https://example.invalid/picture.png"},
        _image("data:image/png;base64,***"),
        _image(_image_url(_png(), "image/jpeg")),
        _image(_image_url(_png(), "image/svg+xml")),
        _image(_image_url(_corrupt_png())),
        {"type": "media", "mime_type": "image/png", "data": "aGVsbG8="},
    ],
)
def test_invalid_images_become_text(block):
    human = HumanMessage(content=["question", block], id="h1")
    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )
    assert update["messages"][0].content == ["question", _OMITTED]


def test_oversized_image_becomes_text(monkeypatch):
    monkeypatch.setattr("src.middleware.ingress_guards_middleware.MAX_IMAGE_BYTES", 2)
    human = HumanMessage(content=[_image(_image_url(_png()))])
    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )
    assert update["messages"][0].content == [_OMITTED]


def test_inline_image_representations_keep_the_validated_bytes():
    url = _image_url(_png())
    encoded = url.split(",", 1)[1]
    human = HumanMessage(
        content=[
            {"type": "image_url", "image_url": url},
            {"type": "input_image", "image_url": url},
            {"type": "image", "url": url},
            {"type": "image", "base64": encoded, "mime_type": "image/png"},
            {
                "type": "image",
                "source_type": "base64",
                "data": encoded,
                "mime_type": "image/png",
            },
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "data": encoded,
                    "media_type": "image/png",
                },
            },
        ]
    )
    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )
    assert update["messages"][0].content == [_image(url)] * 6


@pytest.mark.parametrize(
    "text",
    [
        "How do I use LangGraph?",
        "api_key=[REDACTED_SECRET]",
        "Token: RUNS/server.token",
        'api_key=os.environ["OPENAI_API_KEY"]',
        "api_key: str = Field(...)",
        "password: SecretStr",
        "sort(key=len)",
        "key=lambda x: x.token",
        "token=True secret=False password=None",
        "key=abcdefghijklmnop",
        "key=1234567890123456",
        "key=abc123",
        "token=abcdefghijklmnop123/file",
        "token=abcdefghijklmnop123()",
        "token=abcdefghijklmnop123[0]",
        *[
            f"```python\napi_key={expression}\n```"
            for expression in (
                'os.environ["OPENAI_API_KEY"]',
                'os.getenv("OPENAI_API_KEY")',
                'getpass("API key")',
                "process.env.OPENAI_API_KEY",
            )
        ],
    ],
)
def test_before_agent_leaves_safe_text_and_metadata_unchanged(
    text, run_metadata, redaction_run
):
    human = HumanMessage(content=text, id="h1")
    assert (
        IngressGuardsMiddleware().before_agent(
            {"messages": [human]}, runtime=SimpleNamespace()
        )
        is None
    )
    assert human.content == text
    assert run_metadata == {"existing": True}
    assert redaction_run.root.client.feedback == []
    assert redaction_run.root.client.updates == []
    assert redaction_run.root.end_time is None


def test_before_agent_caps_before_redacting(run_metadata):
    text = "tvly-test123 " + "x" * MAX_MESSAGE_CHARS + " sk-outsidecap"
    human = HumanMessage(content=text, id="h1")

    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )

    assert update["messages"][0].content == "[REDACTED_SECRET] " + "x" * (
        MAX_MESSAGE_CHARS - 13
    )
    assert update["messages"][0].id == "h1"
    assert run_metadata["secret_redacted"] is True


def test_redaction_reaches_downstream_middleware_model_and_history(
    monkeypatch, redaction_run
):
    import asyncio

    from langchain.agents import create_agent
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langgraph.checkpoint.memory import InMemorySaver

    from src.middleware.guardrails_middleware import GuardrailsMiddleware
    from src.middleware.legal_handoff_middleware import LegalHandoffMiddleware

    seen = []
    safe_text = 'Token: RUNS/server.token\napi_key=os.environ["OPENAI_API_KEY"]'

    def observe(messages):
        blocks = [
            block
            for message in messages
            for block in (
                [message.content]
                if isinstance(message.content, str)
                else message.content
            )
        ]
        text = " ".join(
            block if isinstance(block, str) else str(block) for block in blocks
        )
        assert "tvly-test123" not in text
        assert "[REDACTED_SECRET]" in text
        assert all(line in text for line in safe_text.splitlines())
        assert "example.invalid" not in text
        assert _image_url(_corrupt_png()) not in text
        assert "Image omitted" in text

    class LegalObserver(LegalHandoffMiddleware):
        def before_agent(self, state, runtime):
            observe(state["messages"])
            seen.append("legal")
            return super().before_agent(state, runtime)

    class Classifier:
        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, prompt, config=None):
            observe(prompt)
            seen.append("guardrails")
            return {"decision": "ALLOWED", "explanation": "LangChain question"}

    class ModelObserver(BaseCallbackHandler):
        raise_error = True

        def on_chat_model_start(self, serialized, messages, **kwargs):
            assert redaction_run.root.end_time is None
            assert redaction_run.root.client.updates == []
            observe(messages[0])
            seen.append("model")

    guardrails = GuardrailsMiddleware.__new__(GuardrailsMiddleware)
    guardrails.classifier_llms = [("fake", Classifier())]
    guardrails.block_off_topic = True
    monkeypatch.setattr("src.middleware.guardrails_middleware.ALLOWED_SAMPLE_RATE", 0)
    graph = create_agent(
        FakeMessagesListChatModel(responses=[AIMessage(content="Help")]),
        middleware=[IngressGuardsMiddleware(), LegalObserver(), guardrails],
        checkpointer=InMemorySaver(),
    )
    config = {
        "configurable": {"thread_id": "redaction"},
        "callbacks": [ModelObserver()],
    }
    graph.update_state(
        config,
        {
            "messages": [
                HumanMessage(
                    content=["Earlier image", _image(_image_url(_corrupt_png()))],
                    id="old",
                )
            ]
        },
        as_node="model",
    )
    result = asyncio.run(
        graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=[
                            "LangChain search with tvly-test123\n" + safe_text,
                            _image("https://example.invalid/picture.png"),
                        ],
                        id="h1",
                    )
                ]
            },
            config,
        )
    )

    assert seen == ["legal", "guardrails", "model"]
    stored, latest = graph.get_state(config).values["messages"][:2]
    assert stored.id == "old"
    assert stored.content == ["Earlier image", _OMITTED]
    assert latest.id == "h1"
    assert latest.content == [
        "LangChain search with [REDACTED_SECRET]\n" + safe_text,
        _OMITTED,
    ]
    asyncio.run(
        graph.ainvoke({"messages": [HumanMessage(content="More details?")]}, config)
    )
    assert seen == ["legal", "guardrails", "model"] * 2
    assert redaction_run.root.end_time is None
    redaction_run.root.end(outputs={"answer": result["messages"][-1].content})
    assert redaction_run.root.end_time is not None
    assert redaction_run.root.outputs == {"answer": "Help"}


def test_list_content_keeps_shared_truncation_budget(run_metadata):
    image = _image(_image_url(_png()))
    human = HumanMessage(
        content=[
            "x" * (MAX_MESSAGE_CHARS - 13),
            {"type": "text", "text": "tvly-test123 extra"},
            image,
            "discarded",
        ],
        id="h1",
    )
    update = IngressGuardsMiddleware().before_agent(
        {"messages": [human]}, runtime=SimpleNamespace()
    )
    assert update["messages"][0].content == [
        "x" * (MAX_MESSAGE_CHARS - 13),
        {"type": "text", "text": "[REDACTED_SECRET] "},
        image,
        "",
    ]
    assert run_metadata["secret_redacted"] is True


def test_secret_redaction_is_not_quadratic_on_repeated_labels():
    import time

    from src.middleware.ingress_guards_middleware import (
        _SECRET_RE,
        MAX_MESSAGE_CHARS,
    )

    text = ("key=" * MAX_MESSAGE_CHARS)[:MAX_MESSAGE_CHARS]
    start = time.monotonic()
    _SECRET_RE.sub("", text)
    assert time.monotonic() - start < 2.0
