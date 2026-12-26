from langchain_core.messages import AIMessage, HumanMessage

from src.middleware.reply_language_middleware import (
    MARKER,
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
    msgs = [
        HumanMessage("hello"),
        AIMessage("hi"),
        HumanMessage("如果想再加上 store，该怎么写？"),
    ]
    out = add_language_note(msgs)
    assert out is not msgs
    assert MARKER in out[-1].content and "Chinese" in out[-1].content
    assert out[0].content == "hello"
    assert msgs[-1].content == "如果想再加上 store，该怎么写？"  # original untouched
    assert add_language_note(out) is out


def test_latest_english_message_after_language_neutral_reply_gets_no_note():
    msgs = [
        HumanMessage("如何使用"),
        AIMessage("..."),
        HumanMessage("thanks, show python code"),
    ]
    assert add_language_note(msgs) is msgs


def test_list_content():
    msgs = [HumanMessage(content=[{"type": "text", "text": "意图识别"}])]
    out = add_language_note(msgs)
    assert out[0].content[-1]["text"].startswith("\n\n" + MARKER)


def test_english_correction_after_non_latin_reply():
    for correction in ("Please answer in English.", "English?"):
        msgs = [
            HumanMessage("如何使用"),
            AIMessage("下面是使用方法。"),
            AIMessage("", tool_calls=[{"name": "search", "args": {}, "id": "call-1"}]),
            HumanMessage(correction),
        ]
        out = add_language_note(msgs)
        assert out[-1].content.startswith(correction)
        assert (
            "starting with the bold first sentence, in the language of this user message"
            in out[-1].content
        )
        assert msgs[-1].content == correction


def test_ordinary_english_after_english_reply():
    msgs = [
        AIMessage("Here is how to use it."),
        HumanMessage("Can you show an example?"),
    ]
    assert add_language_note(msgs) is msgs


def test_code_only_turn_inherits_language_from_latest_user_prose():
    code = "from langgraph.graph import StateGraph"
    for prose, language in (
        ("请解释一下这个例子。", "Chinese"),
        ("¿Cómo se usa este ejemplo?", None),
    ):
        msgs = [
            HumanMessage("请用中文回答。"),
            HumanMessage(prose),
            HumanMessage("`graph.invoke()`"),
            HumanMessage(code),
        ]
        out = add_language_note(msgs)
        assert out[-1].content.startswith(code)
        assert "earlier user message containing prose" in out[-1].content
        if language:
            assert language in out[-1].content
        else:
            assert "Chinese" not in out[-1].content
            assert "English" not in out[-1].content


def test_code_only_first_turn_defaults_to_english():
    code = "```python\nprint('中文')\n``` `пример` https://example.com/日本語 --- Note: 中文页面"
    out = add_language_note([HumanMessage(code)])
    assert out[-1].content.startswith(code)
    assert "starting with the bold first sentence, in English" in out[-1].content
