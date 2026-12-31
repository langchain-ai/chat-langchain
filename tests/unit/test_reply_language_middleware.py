import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.middleware.reply_language_middleware import (
    MARKER,
    ReplyLanguageMiddleware,
    add_language_note,
    detect_reply_language,
)


def test_detects_short_mixed_chinese():
    assert detect_reply_language("graph.astream 如何用") == "Chinese"
    assert detect_reply_language("entity 相关的内容") == "Chinese"
    assert detect_reply_language("with_fallbacks怎么使用") == "Chinese"


def test_detects_other_scripts():
    assert detect_reply_language("あなたのアーキテクチャを説明して") == "Japanese"
    assert detect_reply_language("체크포인터는 어떻게 쓰나요?").startswith("Korean")
    assert "Cyrillic" in detect_reply_language("как использовать checkpointer")
    assert "Arabic" in detect_reply_language("كيف أستخدم DirectoryLoader")


def test_english_and_latin_get_no_note():
    assert detect_reply_language("how do I use checkpointer?") is None
    assert detect_reply_language("como usar o checkpointer?") is None
    assert detect_reply_language("google") is None


def test_ignores_page_note_and_code():
    q = "fix this ```print('Слайд привет мир')``` please --- Note: The user is viewing 页面"
    assert detect_reply_language(q) is None


def test_note_added_to_last_human_only_and_once():
    msgs = [HumanMessage("hello"), AIMessage("hi"), HumanMessage("如果想再加上 store，该怎么写？")]
    out = add_language_note(msgs)
    assert out is not msgs
    assert MARKER in out[-1].content and "Chinese" in out[-1].content
    assert out[0].content == "hello"
    assert msgs[-1].content == "如果想再加上 store，该怎么写？"  # original untouched
    assert add_language_note(out) is out


def test_latest_english_message_after_chinese_gets_none():
    msgs = [HumanMessage("如何使用"), AIMessage("..."), HumanMessage("thanks, show python code")]
    assert add_language_note(msgs) is msgs


def test_list_content():
    msgs = [HumanMessage(content=[{"type": "text", "text": "意图识别"}])]
    out = add_language_note(msgs)
    assert out[0].content[-1]["text"].startswith("\n\n" + MARKER)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("source", ["Support-Portal", "Chat-LangChain", "Other", None])
async def test_ticket_surface_reaches_model_only(async_call, source):
    from langchain.agents import create_agent
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langgraph.checkpoint.memory import InMemorySaver

    from src.middleware.support_portal_middleware import SupportPortalMiddleware

    seen = []

    class ModelObserver(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            seen.append(messages[0][-1])

    graph = create_agent(
        FakeMessagesListChatModel(responses=[AIMessage("Help")]),
        middleware=[ReplyLanguageMiddleware(), SupportPortalMiddleware()],
        checkpointer=InMemorySaver(),
    ).with_config({"metadata": {"source_type": "Chat-LangChain"}})
    attachment = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png"},
    }
    content = [{"type": "text", "text": "How do I open a ticket?"}, attachment]
    user = HumanMessage(content=content, id="ticket")
    config = {
        "configurable": {"thread_id": "ticket"},
        "callbacks": [ModelObserver()],
        "metadata": {"source_type": source} if source else {},
    }
    inputs = {"messages": [user]}
    if async_call:
        await graph.ainvoke(inputs, config)
        state = await graph.aget_state(config)
    else:
        graph.invoke(inputs, config)
        state = graph.get_state(config)

    assert len(seen) == 1
    if source == "Support-Portal":
        assert seen[0].content[:-1] == content
        assert (
            "**Contact support** button appears below each of your replies"
            in seen[0].text
        )
    else:
        assert seen[0].content == content
    assert state.values["messages"][0] == user
    assert user.content == content
