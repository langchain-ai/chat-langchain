import { Client } from "langsmith/client"
import { LANGGRAPH_API_URL } from "@/lib/constants/api"
import {
  handleLangSmithCapability,
  type LangSmithCapabilityClient,
} from "@/lib/server/langsmith-capability"
import {
  createLangSmithCapabilityClient,
  projectIdResolver,
} from "@/lib/server/langsmith-client"

export const runtime = "nodejs"

let langsmithClient: LangSmithCapabilityClient | null = null

/**
 * Needs LANGSMITH_API_KEY plus the agent's tracing project: v2 run reads are
 * scoped to a project. Prefer LANGSMITH_PROJECT_ID; resolving
 * LANGSMITH_PROJECT (a name) needs the key to list projects, which the
 * production service key cannot.
 */
function getLangSmithClient(): LangSmithCapabilityClient | null {
  if (langsmithClient) return langsmithClient

  const apiKey = process.env.LANGSMITH_API_KEY
  if (!apiKey) return null

  const client = new Client({
    apiKey,
    ...(process.env.LANGSMITH_ENDPOINT
      ? { apiUrl: process.env.LANGSMITH_ENDPOINT }
      : {}),
  })
  const resolveProjectId = projectIdResolver(client, {
    projectId: process.env.LANGSMITH_PROJECT_ID,
    projectName: process.env.LANGSMITH_PROJECT,
  })
  if (!resolveProjectId) return null

  langsmithClient = createLangSmithCapabilityClient(client, resolveProjectId)
  return langsmithClient
}

export async function POST(
  request: Request,
  context: { params: Promise<{ capabilityId: string }> }
) {
  const client = getLangSmithClient()
  if (!client) {
    return Response.json(
      { error: "LangSmith integration is unavailable" },
      { status: 503 }
    )
  }

  const { capabilityId } = await context.params
  return handleLangSmithCapability(request, capabilityId, {
    client,
    fetch,
    langgraphUrl: LANGGRAPH_API_URL,
  })
}
