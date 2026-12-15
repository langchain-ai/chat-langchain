import assert from "node:assert/strict"
import { existsSync } from "node:fs"
import { registerHooks } from "node:module"
import test from "node:test"
import type { LangSmithAuth } from "../lib/api/langsmith.ts"
import { loadHistoryRunSummaries, restoreThreadMessages } from "../lib/utils/chat/history.ts"
import type { Message } from "../lib/types/messages.ts"

const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "react") {
      return { url: "data:text/javascript,export const useCallback = (callback) => callback", shortCircuit: true }
    }
    if (specifier.startsWith("@/") || specifier.startsWith(".")) {
      const base = specifier.startsWith("@/")
        ? new URL(`../${specifier.slice(2)}`, import.meta.url)
        : new URL(specifier, context.parentURL)
      for (const suffix of [".ts", "/index.ts"]) {
        const url = new URL(`${base.href}${suffix}`)
        if (existsSync(url)) return nextResolve(url.href, context)
      }
    }
    return nextResolve(specifier, context)
  },
})
process.env.NEXT_PUBLIC_LANGGRAPH_API_URL = "http://127.0.0.1:2024"
const { useStreamHandler } = await import("../lib/hooks/chat/use-stream-handler.ts")
const { readRun } = await import("../lib/api/langsmith.ts")
hooks.deregister()

type Chunk = { event: string; data: unknown }
const ai = (content: string, id = "answer") => ({ type: "ai", id, content, tool_calls: [] })
const values = (content: string, id = "answer"): Chunk => ({ event: "values", data: { messages: [ai(content, id)] } })
const tokens = (content: string): Chunk => ({ event: "messages", data: [ai(content), {}] })

async function stream(chunks: Chunk[], interruptAt = -1, graphSteps = chunks.length, auth: LangSmithAuth = { token: null }) {
  let messages: Message[] = []
  const states: Message[][] = []
  const shouldInterruptRef = { current: false }
  const client = {
    runs: {
      async *stream(_threadId: string, _agent: string, options: { config: { recursion_limit: number } }) {
        if (options.config.recursion_limit < graphSteps) throw new Error("Graph recursion limit reached")
        for (const [index, chunk] of chunks.entries()) {
          if (index === interruptAt) shouldInterruptRef.current = true
          yield chunk
        }
      },
    },
  }
  const { processStream } = useStreamHandler({
    client: client as never,
    threadId: "thread",
    setMessages: (update) => {
      messages = typeof update === "function" ? update(messages) : update
      states.push(messages)
    },
    shouldInterruptRef,
    auth,
  })
  const result = await processStream("Question", "reply")
  return { message: messages.find((message) => message.id === "reply")!, result, states }
}

test("same-id validated values replace streamed links through completion", async () => {
  const draft = "Read https://docs.launchchain.com/x for details."
  const corrected = "See the documentation for details."
  const { message, result, states } = await stream([
    values("Previous answer", "previous"),
    tokens(draft),
    values(corrected),
  ])
  assert.ok(states.some((messages) => messages.some((message) => message.content === draft)))
  assert.equal(message.content, corrected)
  assert.doesNotMatch(message.content, /launchchain/)
  assert.equal(message.status, "completed")
  assert.equal(result.assistantContent, corrected)
})

test("subgraph, subagent JSON, and tool-call values preserve the streamed answer", async () => {
  for (const chunk of [
    { ...values("Subgraph answer"), event: "values|research" },
    values('{"answer":"Subagent answer"}'),
    { event: "values", data: { messages: [{ ...ai("Calling tool"), tool_calls: [{ id: "call", name: "search", args: {} }] }] } },
  ]) {
    const { message } = await stream([values("Previous", "previous"), tokens("Main answer"), chunk])
    assert.equal(message.content, "Main answer")
  }
})

test("baseline previous-turn values do not become the new answer", async () => {
  const { message } = await stream([values("Previous", "previous"), values("Previous", "previous")])
  assert.equal(message.content, "(No response generated)")
})

test("a new final answer without token events still appears", async () => {
  const { message } = await stream([values("Previous", "previous"), values("New answer")])
  assert.equal(message.content, "New answer")
})

test("interruption keeps partial content and ignores subsequent values", async () => {
  const { message, result } = await stream([
    values("Previous", "previous"), tokens("Partial answer"), values("Final answer"),
  ], 2)
  assert.equal(message.content, "Partial answer")
  assert.equal(message.status, "interrupted")
  assert.equal(message.wasInterrupted, true)
  assert.equal(result.assistantContent, "Partial answer")
})

test("a research turn that needs more than 100 graph steps returns a final answer", async () => {
  const answer = "Research complete."
  const { message, result } = await stream([values("Previous", "previous"), values(answer)], -1, 120)
  assert.equal(message.status, "completed")
  assert.equal(result.assistantContent, answer)
})

const runSummary = {
  prompt_tokens: 12,
  completion_tokens: 8,
  total_tokens: 20,
  start_time: "2026-01-01T00:00:00Z",
  end_time: "2026-01-01T00:00:01Z",
}
const runAuth = { token: "test-token", region: "us" }

function runRequest(_input: unknown, options?: RequestInit) {
  return Promise.resolve(Response.json({ data: runSummary }))
}

function assertOnlyRunRead(calls: { arguments: unknown[] }[]) {
  assert.deepEqual(calls.map(({ arguments: args }) => JSON.parse((args[1] as RequestInit).body as string)), [
    { action: "read", run_id: "run", thread_id: "thread" },
  ])
}

test("stream completion reads usage without sharing a trace", async ({ mock }) => {
  mock.timers.enable({ apis: ["setTimeout"] })
  const requests = mock.method(globalThis, "fetch", runRequest)
  const chunks = [{ event: "metadata", data: { run_id: "run" } }, values("Final answer")]
  const { result, states } = await stream(chunks, -1, chunks.length, runAuth)

  assert.equal(result.runId, "run")
  mock.timers.tick(1000)
  await new Promise<void>((resolve) => setImmediate(resolve))
  assertOnlyRunRead(requests.mock.calls)
  assert.equal(states.at(-1)?.find((message) => message.id === "reply")?.usageMetadata?.total_tokens, 20)
})

test("history enrichment reads a private summary without sharing a trace", async ({ mock }) => {
  const requests = mock.method(globalThis, "fetch", runRequest)
  const messages = restoreThreadMessages([
    { type: "ai", id: "answer", content: "Final answer", run_id: "run" },
  ], "thread")
  const [update] = await loadHistoryRunSummaries(messages, (runId) => readRun(runId, "thread", runAuth))

  assertOnlyRunRead(requests.mock.calls)
  assert.equal(update?.messageId, "answer")
  assert.equal(update?.usageMetadata.total_tokens, 20)
  assert.equal(update?.thinkingDuration, 1000)
})
