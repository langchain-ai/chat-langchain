import type { Client } from "langsmith/client"
import type { LangSmithCapabilityClient } from "./langsmith-capability.ts"

/**
 * Adapts the LangSmith SDK to the capability handler using the SmithDB v2 API
 * (`client.runs.retrieve`, `client.traces.listRuns`, `client.runs.share`).
 * The v1 `readRun` / `shareRun` calls are removed on Jan 31, 2027:
 * https://docs.langchain.com/langsmith/smithdb-sdk-migration-runs
 */

export type LangSmithSdkClient = Pick<
  Client,
  | "runs"
  | "traces"
  | "sessions"
  | "createFeedback"
  | "updateFeedback"
  | "readFeedback"
  | "deleteFeedback"
  | "listFeedback"
>

/** Fields the capability handler needs to scope a run to a thread. */
const RUN_SELECTS = [
  "ID",
  "STATUS",
  "START_TIME",
  "END_TIME",
  "TRACE_ID",
  "THREAD_ID",
  "METADATA",
] as const

const USAGE_SELECTS = [
  "ID",
  "PARENT_RUN_IDS",
  "END_TIME",
  "PROMPT_TOKENS",
  "COMPLETION_TOKENS",
  "TOTAL_TOKENS",
  "PROMPT_COST",
  "COMPLETION_COST",
  "TOTAL_COST",
] as const

const USAGE_FIELDS = [
  "prompt_tokens",
  "completion_tokens",
  "total_tokens",
  "prompt_cost",
  "completion_cost",
  "total_cost",
] as const

/** Allows for clock skew between this server and LangSmith. */
const USAGE_WINDOW_SLACK_MS = 60_000

export interface LangSmithProjectConfig {
  projectId?: string
  projectName?: string
}

/**
 * Returns a cached lookup of the tracing project's id, or null when no project
 * is configured. A failed lookup is retried on the next call.
 */
export function projectIdResolver(
  client: Pick<LangSmithSdkClient, "sessions">,
  { projectId, projectName }: LangSmithProjectConfig
): (() => Promise<string>) | null {
  if (projectId) return async () => projectId
  if (!projectName) return null

  let pending: Promise<string> | null = null
  const lookup = async (): Promise<string> => {
    for await (const session of client.sessions.listV2({
      name: projectName,
      page_size: 1,
    })) {
      if (session.name === projectName) return session.id
      break
    }
    throw new Error(`LangSmith project "${projectName}" was not found`)
  }

  return () => {
    pending ??= lookup().catch((error) => {
      pending = null
      throw error
    })
    return pending
  }
}

function stringField(run: Record<string, unknown>, field: string): string {
  const value = run[field]
  if (typeof value !== "string" || !value) {
    throw new Error(`Run is missing ${field}`)
  }
  return value
}

function emptyUsage(): Record<string, number> {
  return Object.fromEntries(USAGE_FIELDS.map((field) => [field, 0]))
}

function hasEnded(run: Record<string, unknown>): boolean {
  return typeof run.end_time === "string" && run.end_time.length > 0
}

/**
 * Sums token and cost usage over the LLM calls under `run`. v2 runs no longer
 * roll child usage up into their parent, so a root run reports none itself.
 *
 * Returns zero usage while any of those LLM calls is still in progress, so
 * callers that poll until `total_tokens > 0` never keep a partial sum.
 */
function sumUsage(
  runId: string,
  llmRuns: Array<Record<string, unknown>>
): Record<string, number> {
  const usage = emptyUsage()
  for (const llmRun of llmRuns) {
    const parents = llmRun.parent_run_ids
    const inSubtree =
      llmRun.id === runId ||
      (Array.isArray(parents) && parents.includes(runId))
    if (!inSubtree) continue
    if (!hasEnded(llmRun)) return emptyUsage()
    for (const field of USAGE_FIELDS) {
      const value = Number(llmRun[field] ?? 0)
      if (Number.isFinite(value)) usage[field] += value
    }
  }
  return usage
}

export function createLangSmithCapabilityClient(
  client: LangSmithSdkClient,
  resolveProjectId: () => Promise<string>
): LangSmithCapabilityClient {
  return {
    async readRun(runId) {
      return client.runs.retrieve(runId, {
        project_id: await resolveProjectId(),
        selects: [...RUN_SELECTS],
      })
    },

    async readRunUsage(run) {
      // Child runs are not all ingested until the run itself has ended.
      if (!hasEnded(run)) return emptyUsage()
      const runId = stringField(run, "id")
      const traceId = stringField(run, "trace_id")
      const startTime =
        typeof run.start_time === "string" ? run.start_time : undefined
      const window = startTime
        ? {
            min_start_time: startTime,
            max_start_time: new Date(
              Date.now() + USAGE_WINDOW_SLACK_MS
            ).toISOString(),
          }
        : {}
      const { items = [] } = await client.traces.listRuns(traceId, {
        project_id: await resolveProjectId(),
        filter: 'eq(run_type, "llm")',
        selects: [...USAGE_SELECTS],
        ...window,
      })
      return sumUsage(runId, items as Array<Record<string, unknown>>)
    },

    async shareRun(runId, run) {
      const projectId = await resolveProjectId()
      await client.runs.share.create(runId, {
        session_id: projectId,
        trace_id: stringField(run, "trace_id"),
      })
      const shared = await client.runs.retrieve(runId, {
        project_id: projectId,
        selects: ["SHARE_URL"],
      })
      if (!shared.share_url) throw new Error("Run has no share URL")
      return shared.share_url
    },

    async createFeedback(runId, key, options) {
      const feedback = await client.createFeedback({
        runId,
        key,
        sessionId: await resolveProjectId(),
        ...options,
      })
      return { id: feedback.id }
    },

    updateFeedback: (feedbackId, options) =>
      client.updateFeedback(feedbackId, options),
    readFeedback: (feedbackId) => client.readFeedback(feedbackId),
    deleteFeedback: (feedbackId) => client.deleteFeedback(feedbackId),
    listFeedback: (options) => client.listFeedback(options),
  }
}
