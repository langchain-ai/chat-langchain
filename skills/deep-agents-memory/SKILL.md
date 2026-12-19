---
name: deep-agents-memory
description: Deep Agents memory, conversation history, persistence, checkpointers, InMemorySaver, thread_id, stores, backends, and per-user memory.
---

## Deep Agents Memory: Start From This Answer

For any question about how a Deep Agent remembers (conversation history, persistence, threads, checkpointers, stores, `/memories/`, memory files, per-user memory), start from this answer. Still read `/oss/python/deepagents/memory.mdx` and `/oss/python/deepagents/backends.mdx` before answering, plus `/oss/python/deepagents/going-to-production.mdx` for `thread_id` and deployment, `/oss/python/deepagents/context-engineering.mdx` for summarization and offloading, and the `/oss/javascript/deepagents/` pages for JavaScript. If a page you read differs from this section on a fact or an API, the page wins.

**A Deep Agent has two separate kinds of memory, and each needs its own piece:**

- **Short-term memory (one conversation):** the message history and the default `StateBackend` files of one thread. A checkpointer saves it under the `thread_id` in `config`. Reuse the `thread_id` to continue a conversation; a new `thread_id` starts fresh.
- **Long-term memory (across conversations):** files under a path, usually `/memories/`, that a `CompositeBackend` routes to a `StoreBackend`. They live in the LangGraph store passed as `store=` to `create_deep_agent`, not to the backend.

Pass both `checkpointer=` and `store=` when an app needs both. On LangSmith Deployment both are provisioned for you, so omit them.

```python
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_deep_agent(
    model="anthropic:claude-sonnet-5",
    checkpointer=InMemorySaver(),  # RAM only, lost on restart
)

config = {"configurable": {"thread_id": "chat-1"}}
agent.invoke({"messages": [{"role": "user", "content": "Hi, I'm Bob"}]}, config=config)
agent.invoke({"messages": [{"role": "user", "content": "What's my name?"}]}, config=config)  # same thread_id, so it remembers
```

```python
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

agent = create_deep_agent(
    model="anthropic:claude-sonnet-5",
    store=InMemoryStore(),  # good for local dev; omit on LangSmith Deployment
    backend=CompositeBackend(
        default=StateBackend(),  # everything else stays in the thread
        routes={
            "/memories/": StoreBackend(namespace=lambda _rt: ("memories",)),  # persists across threads
        },
    ),
    system_prompt="When users tell you their preferences, save them to /memories/user_preferences.txt so you remember them in future conversations.",
)
```

**Rules for memory answers:**

- The agent writes long-term memory itself with its `write_file` and `edit_file` tools, during the conversation by default, and every write shows as a tool call in the trace. Tell it in the system prompt what to save and where. `/memories/` starts empty and nothing lands there without such a call. Updating memory between conversations (background consolidation) is a separate agent you schedule, not a default.
- Paths passed to `memory=` (for example `memory=["/memories/AGENTS.md"]`) are loaded into the system prompt at startup. Skills load only their descriptions at startup, and other files are read only when the agent calls `read_file`.
- Always pass `namespace` to `StoreBackend` (the docs mark it required from v0.5.0); it decides who shares the files. For per-user memory on LangSmith Deployment use `namespace=lambda rt: (rt.server_info.user.identity,)`. `rt.server_info` is only set on a deployment, so outside one read the user id from `rt.context` (set with `context_schema=` and `context=`).
- A per-user store namespace scopes long-term files only. For short-term checkpoints in a self-hosted multi-user app, get the user ID from server-side authentication. Generate and record a fresh thread ID for that user before the first graph call. For any supplied ID, check the recorded owner and reject unknown or foreign IDs before chat (`invoke` or `ainvoke`), resume, or state reads. Use the FastAPI pattern in `/skills/checkpointer-recipes/SKILL.md`. On LangSmith Deployment, use the documented [custom authentication and authorization handlers](https://docs.langchain.com/langsmith/set-up-custom-auth).
- To seed memory through the store directly, drop the route prefix from the key, as the docs' organization-level memory example does: the file `/policies/compliance.md` is stored under key `/compliance.md`.
- No built-in tool searches past conversations; the memory page shows wrapping thread search in your own tool.
- Summarization, offloading and prompt caching manage the current context window and cost. They are not memory and do not replace a checkpointer or a store. Never describe fallback, retry, caching or automatic memory behavior that the page you read does not state.
- If the user has ruled out a backend or checkpointer (SQLite, Postgres, a database, local disk), do not suggest it again. Answer within their constraint, or say the docs show no option that meets it.
