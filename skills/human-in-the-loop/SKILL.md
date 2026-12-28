---
name: human-in-the-loop
description: LangChain and Deep Agents tool approvals, HumanInTheLoopMiddleware, interrupt_on, batched and per-call interrupts, invoke output versions, and Command resume.
---

## Human-in-the-loop

Check the user's installed LangChain, LangGraph, and Deep Agents versions before choosing an example. Read the relevant versioned [LangChain HITL guide](https://docs.langchain.com/oss/python/langchain/human-in-the-loop), [LangGraph interrupts guide](https://docs.langchain.com/oss/python/langgraph/interrupts), and [Deep Agents HITL guide](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop). Docs for the installed versions take precedence over these recipes.

1. **Use one approval mode throughout.** Default batched approval and Deep Agents approval use an interrupt value containing `action_requests` and `review_configs`. Read the corresponding `allowed_decisions` for each action and resume with `Command(resume={"decisions": [...]})`, supplying one allowed decision per action in request order. On releases without the `interrupt_mode` constructor keyword, omit it and use default batched behavior.
2. **Use per-call approval with LangChain 1.4.6 or later.** Select `interrupt_mode="per_call"` on `HumanInTheLoopMiddleware` and resume with a mapping of interrupt IDs to individual decisions. Reserve `response_schema` for per-call HITL and follow the installed version's schema contract.
3. **Match the interrupt accessor to the producing call.** Default v1 invoke returns a dictionary. Read `result["__interrupt__"]` when an interrupt is present. For `.interrupts`, pass `version="v2"` on every invoke whose result is read that way, including the initial invoke. Verify LangGraph support independently of approval mode. Use v1 when v2 support is unavailable or unverified, and identify any requested feature that requires an upgrade. For streaming, use the interrupt accessor documented for the selected stream mode and output version.
4. **Resume the same checkpointed thread.** Use the same checkpointer and `thread_id` for the initial call and resume. In an interactive application, collect the human's decisions before resuming.

Both examples use `langchain-openai` and an `OPENAI_API_KEY`. They use an in-memory checkpointer for local demonstrations and ask for approval at the terminal.

### Recipe 1: Default batched approval with v1 output

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


def publish_note(text: str) -> str:
    """Simulate publishing a note."""
    return f"Published: {text}"


agent = create_agent(
    "openai:gpt-4o-mini",
    tools=[publish_note],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={"publish_note": {"allowed_decisions": ["approve", "reject"]}}
        )
    ],
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "batched-demo"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Use publish_note to publish 'Hello'."}]},
    config=config,
)

if "__interrupt__" in result:
    request = result["__interrupt__"][0].value
    decisions = []
    for action, review in zip(
        request["action_requests"], request["review_configs"], strict=True
    ):
        allowed = review["allowed_decisions"]
        choice = input(f"{action} ({'/'.join(allowed)}): ").strip()
        if choice not in allowed:
            raise ValueError(f"Expected one of {allowed}")
        decisions.append({"type": choice})
    result = agent.invoke(Command(resume={"decisions": decisions}), config=config)
```

### Recipe 2: Per-call approval with v2 output

Use `langchain>=1.4.6` and a LangGraph release that supports v2 invoke output.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


def publish_note(text: str) -> str:
    """Simulate publishing a note."""
    return f"Published: {text}"


agent = create_agent(
    "openai:gpt-4o-mini",
    tools=[publish_note],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={"publish_note": {"allowed_decisions": ["approve", "reject"]}},
            interrupt_mode="per_call",
        )
    ],
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "per-call-demo"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Use publish_note to publish 'Hello'."}]},
    config=config,
    version="v2",
)

if result.interrupts:
    decisions = {}
    for pending in result.interrupts:
        choice = input(f"{pending.value} (approve/reject): ").strip()
        if choice not in {"approve", "reject"}:
            raise ValueError("Expected approve or reject")
        decisions[pending.id] = {"type": choice}
    result = agent.invoke(Command(resume=decisions), config=config, version="v2")
```
