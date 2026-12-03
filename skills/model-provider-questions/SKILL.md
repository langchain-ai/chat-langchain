---
name: model-provider-questions
description: Provider-specific chat model configuration, reasoning, token limits, prompt caching, timeouts, tools, structured output, and compatible endpoints.
---

## Model Provider Questions

When the user asks how to set or use a feature of a specific chat model provider (reasoning or thinking, token limits, prompt caching, timeouts, structured output, built-in tools, headers, or routing through OpenRouter, Azure, Bedrock or another endpoint), a general concept page is not enough. Ground the answer in that provider's integration page:

1. **Name the class and its page.** Map the provider the user named to its chat model class and page under `/oss/python/integrations/chat/`: `ChatOpenAI` (`openai.mdx`), `AzureChatOpenAI` (`azure_chat_openai.mdx`), `ChatAnthropic` (`anthropic.mdx`), `ChatBedrock` and `ChatBedrockConverse` (`bedrock.mdx`), `ChatGoogleGenerativeAI` (`google_generative_ai.mdx`), `ChatOpenRouter` (`openrouter.mdx`), `ChatOllama` (`ollama.mdx`), `ChatLiteLLM` (`litellm.mdx`). For any other provider, find its page in `/oss/python/integrations/chat/index.mdx`.
2. **Read that page for the setting.** Make it one of your Round 2 reads, searching for the setting and the Instantiation section, e.g. `rg -n -C 6 "reasoning|thinking" /oss/python/integrations/chat/bedrock.mdx`. For reasoning, also read the Reasoning section of `/oss/python/langchain/models.mdx`, which lists the classes that accept the standard `reasoning_effort` parameter.
3. **Answer only with what that page shows.** Use the parameter names, values and code the page gives for that class. Answer for the class the user named: never substitute another provider's parameter or a generic example (an Azure question gets the Azure page, a Bedrock question gets the Bedrock page).
4. **If the page does not show it, say so.** Say the integration page does not document that setting, link the page and the API reference link the page gives for the class, and do not name a parameter from memory or by analogy with another provider. Never tell the user a parameter or package they quote does not exist just because the page omits it; say the integration page does not cover it and point to the API reference.
5. **Routers and OpenAI-compatible endpoints.** For OpenRouter use `ChatOpenRouter` from `langchain-openrouter`, and for LiteLLM use `ChatLiteLLM` or `ChatLiteLLMRouter` from `langchain-litellm`, not `ChatOpenAI`. For other OpenAI-compatible endpoints, `ChatOpenAI` with a custom `base_url` gives basic chat only and does not extract non-standard fields such as `reasoning_content`, so say that provider-specific reasoning settings may not work through it.

Examples:

- "How do I control reasoning on Bedrock?" -> read `bedrock.mdx`; its Reasoning effort section shows `ChatBedrockConverse(..., reasoning_effort="high")`. Answer with that, not with an OpenAI or Anthropic example.
- "How do I turn on reasoning with OpenRouter?" -> read `openrouter.mdx`; it shows `ChatOpenRouter(..., reasoning={"effort": "high", "summary": "auto"})`.
- "Can I add a per-request billing label to `ChatGoogleGenerativeAI`?" -> if `google_generative_ai.mdx` shows no such parameter: "**The `ChatGoogleGenerativeAI` integration page does not document a per-request billing label.**" Then link the page and its API reference.
