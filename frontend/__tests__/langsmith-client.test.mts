import assert from "node:assert/strict"
import test from "node:test"
import {
  createLangSmithCapabilityClient,
  projectIdResolver,
  type LangSmithSdkClient,
} from "../lib/server/langsmith-client.ts"

const PROJECT_ID = "00000000-0000-0000-0000-0000000000aa"
const ROOT_ID = "00000000-0000-0000-0000-000000000001"
const CHILD_ID = "00000000-0000-0000-0000-000000000002"

function fakeSdk(overrides: Record<string, unknown> = {}): LangSmithSdkClient {
  return {
    runs: {
      async retrieve() {
        return {}
      },
      share: { async create() { return { share_token: "token" } } },
    },
    traces: { async listRuns() { return { items: [] } } },
    sessions: {
      async *listV2() {},
    },
    async createFeedback() { return { id: "feedback-id" } },
    async updateFeedback() {},
    async readFeedback() { return {} },
    async deleteFeedback() {},
    async *listFeedback() {},
    ...overrides,
  } as unknown as LangSmithSdkClient
}

test("is unconfigured without a project id or name", () => {
  assert.equal(projectIdResolver(fakeSdk(), {}), null)
})

test("prefers an explicit project id over a lookup", async () => {
  let looked = false
  const resolve = projectIdResolver(
    fakeSdk({ sessions: { async *listV2() { looked = true } } }),
    { projectId: PROJECT_ID, projectName: "docs-agent" }
  )
  assert.equal(await resolve!(), PROJECT_ID)
  assert.equal(looked, false)
})

test("looks the project up by exact name once", async () => {
  let lookups = 0
  let params: unknown
  const resolve = projectIdResolver(
    fakeSdk({
      sessions: {
        async *listV2(query: unknown) {
          lookups += 1
          params = query
          yield { id: PROJECT_ID, name: "docs-agent" }
        },
      },
    }),
    { projectName: "docs-agent" }
  )
  assert.equal(await resolve!(), PROJECT_ID)
  assert.equal(await resolve!(), PROJECT_ID)
  assert.equal(lookups, 1)
  assert.deepEqual(params, { name: "docs-agent", page_size: 1 })
})

test("retries a project lookup that found nothing", async () => {
  let lookups = 0
  const resolve = projectIdResolver(
    fakeSdk({ sessions: { async *listV2() { lookups += 1 } } }),
    { projectName: "missing" }
  )
  await assert.rejects(resolve!(), /not found/)
  await assert.rejects(resolve!(), /not found/)
  assert.equal(lookups, 2)
})

test("reads runs through the v2 API scoped to the project", async () => {
  let call: { runId: string; params: Record<string, unknown> } | undefined
  const client = createLangSmithCapabilityClient(
    fakeSdk({
      runs: {
        async retrieve(runId: string, params: Record<string, unknown>) {
          call = { runId, params }
          return { id: runId, thread_id: "thread" }
        },
      },
    }),
    async () => PROJECT_ID
  )

  assert.deepEqual(await client.readRun(ROOT_ID), { id: ROOT_ID, thread_id: "thread" })
  assert.equal(call?.runId, ROOT_ID)
  assert.equal(call?.params.project_id, PROJECT_ID)
  const selects = call?.params.selects as string[]
  for (const field of ["ID", "TRACE_ID", "THREAD_ID", "METADATA", "START_TIME", "END_TIME"]) {
    assert.ok(selects.includes(field), `selects ${field}`)
  }
})

test("sums usage over the LLM calls under the run", async () => {
  let call: { traceId: string; params: Record<string, unknown> } | undefined
  const client = createLangSmithCapabilityClient(
    fakeSdk({
      traces: {
        async listRuns(traceId: string, params: Record<string, unknown>) {
          call = { traceId, params }
          return {
            items: [
              { id: "llm-1", parent_run_ids: [ROOT_ID], end_time: "2026-12-01T00:00:05Z", prompt_tokens: 10, completion_tokens: 5, total_tokens: 15, prompt_cost: 0.01, completion_cost: 0.02, total_cost: 0.03 },
              { id: "llm-2", parent_run_ids: [ROOT_ID, CHILD_ID], end_time: "2026-12-01T00:00:06Z", prompt_tokens: 1, completion_tokens: 2, total_tokens: 3, total_cost: 0.5 },
              { id: "llm-other", parent_run_ids: ["someone-else"], total_tokens: 1_000 },
            ],
          }
        },
      },
    }),
    async () => PROJECT_ID
  )

  const usage = await client.readRunUsage({
    id: ROOT_ID,
    trace_id: ROOT_ID,
    start_time: "2026-12-01T00:00:00Z",
    end_time: "2026-12-01T00:00:10Z",
  })

  assert.deepEqual(usage, {
    prompt_tokens: 11,
    completion_tokens: 7,
    total_tokens: 18,
    prompt_cost: 0.01,
    completion_cost: 0.02,
    total_cost: 0.53,
  })
  assert.equal(call?.traceId, ROOT_ID)
  assert.equal(call?.params.project_id, PROJECT_ID)
  assert.equal(call?.params.filter, 'eq(run_type, "llm")')
  assert.equal(call?.params.min_start_time, "2026-12-01T00:00:00Z")
  assert.equal(typeof call?.params.max_start_time, "string")
})

const ZERO_USAGE = {
  prompt_tokens: 0,
  completion_tokens: 0,
  total_tokens: 0,
  prompt_cost: 0,
  completion_cost: 0,
  total_cost: 0,
}

test("reports no usage until the run has ended", async () => {
  let listed = false
  const client = createLangSmithCapabilityClient(
    fakeSdk({
      traces: {
        async listRuns() {
          listed = true
          return { items: [] }
        },
      },
    }),
    async () => PROJECT_ID
  )

  const usage = await client.readRunUsage({
    id: ROOT_ID,
    trace_id: ROOT_ID,
    start_time: "2026-12-01T00:00:00Z",
  })

  assert.deepEqual(usage, ZERO_USAGE)
  assert.equal(listed, false)
})

test("reports no usage while an LLM call under the run is in progress", async () => {
  const client = createLangSmithCapabilityClient(
    fakeSdk({
      traces: {
        async listRuns() {
          return {
            items: [
              { id: "llm-1", parent_run_ids: [ROOT_ID], end_time: "2026-12-01T00:00:05Z", total_tokens: 15 },
              { id: "llm-2", parent_run_ids: [ROOT_ID], total_tokens: 3 },
            ],
          }
        },
      },
    }),
    async () => PROJECT_ID
  )

  const usage = await client.readRunUsage({
    id: ROOT_ID,
    trace_id: ROOT_ID,
    start_time: "2026-12-01T00:00:00Z",
    end_time: "2026-12-01T00:00:10Z",
  })

  assert.deepEqual(usage, ZERO_USAGE)
})

test("shares the trace and returns its share URL", async () => {
  let shareCall: unknown
  const client = createLangSmithCapabilityClient(
    fakeSdk({
      runs: {
        share: {
          async create(runId: string, body: unknown) {
            shareCall = { runId, body }
            return { share_token: "token" }
          },
        },
        async retrieve(_runId: string, params: { selects: string[] }) {
          assert.deepEqual(params.selects, ["SHARE_URL"])
          return { share_url: "https://smith.langchain.com/public/token/r" }
        },
      },
    }),
    async () => PROJECT_ID
  )

  const url = await client.shareRun(CHILD_ID, { id: CHILD_ID, trace_id: ROOT_ID })
  assert.equal(url, "https://smith.langchain.com/public/token/r")
  assert.deepEqual(shareCall, {
    runId: CHILD_ID,
    body: { session_id: PROJECT_ID, trace_id: ROOT_ID },
  })
})

test("creates feedback with the run's project", async () => {
  let params: Record<string, unknown> | undefined
  const client = createLangSmithCapabilityClient(
    fakeSdk({
      async createFeedback(input: Record<string, unknown>) {
        params = input
        return { id: "feedback-id" }
      },
    }),
    async () => PROJECT_ID
  )

  const feedback = await client.createFeedback(ROOT_ID, "ux.thumb_vote", {
    score: 1,
    value: "positive",
    comment: "nice",
    sourceInfo: { mda_actor_id: "owner" },
    feedbackSourceType: "api",
  })

  assert.deepEqual(feedback, { id: "feedback-id" })
  assert.deepEqual(params, {
    runId: ROOT_ID,
    key: "ux.thumb_vote",
    sessionId: PROJECT_ID,
    score: 1,
    value: "positive",
    comment: "nice",
    sourceInfo: { mda_actor_id: "owner" },
    feedbackSourceType: "api",
  })
})
