import assert from "node:assert/strict"
import { registerHooks } from "node:module"
import test, { beforeEach } from "node:test"
import { signGuestToken } from "../lib/server/guest-token.ts"

const guestTokenUrl = new URL("../lib/server/guest-token.ts", import.meta.url)
const cookieStubUrl = `data:text/javascript,${encodeURIComponent(`
  let cached
  export function setCached(value) { cached = value }
  export async function cookies() { return { get: () => cached && { value: cached } } }
`)}`
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "next/headers") return { url: cookieStubUrl, shortCircuit: true }
    if (specifier === "next/server") return nextResolve("next/server.js", context)
    if (specifier === "@/lib/server/guest-token") return nextResolve(guestTokenUrl.href, context)
    return nextResolve(specifier, context)
  },
})
const { POST } = await import("../app/api/auth/guest/route.ts")
const { setCached } = await import(cookieStubUrl)
hooks.deregister()

const SECRET = "test-guest-secret"
const request = new Request("https://chat.example.invalid/api/auth/guest", { method: "POST" })

beforeEach(() => {
  process.env.GUEST_AUTH_SECRET = SECRET
  process.env.NEXT_PUBLIC_LANGGRAPH_API_URL = "https://engine.example.invalid"
  delete process.env.NEXT_PUBLIC_LANGGRAPH_API_URL_EXTERNAL
  setCached(undefined)
})

async function assertUnavailable(response: Response) {
  assert.equal(response.status, 503)
  assert.equal(response.headers.get("set-cookie"), null)
  assert.deepEqual(await response.json(), { error: "Guest authentication is unavailable" })
}

const failures: Record<string, () => Response> = {
  "HTTP failure": () => new Response(null, { status: 502 }),
  "network failure": () => { throw new TypeError("fetch failed") },
  "timeout": () => { throw new DOMException("Timed out", "TimeoutError") },
  "invalid JSON": () => new Response("not JSON"),
  "missing token": () => Response.json({}),
  "invalid token": () => Response.json({ token: "invalid" }),
}

for (const [name, fail] of Object.entries(failures)) {
  test(`does not issue a guest session on engine ${name}`, async (t) => {
    const fetch = t.mock.method(globalThis, "fetch", async () => fail())
    await assertUnavailable(await POST(request))
    assert.equal(fetch.mock.callCount(), 1)
  })
}

test("requires an engine URL for a new guest session", async (t) => {
  delete process.env.NEXT_PUBLIC_LANGGRAPH_API_URL
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response(null))
  await assertUnavailable(await POST(request))
  assert.equal(fetch.mock.callCount(), 0)
})

test("propagates the engine's rate limit without issuing a guest session", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(null, {
    status: 429,
    headers: { "Retry-After": "60" },
  }))
  const response = await POST(request)
  assert.equal(response.status, 429)
  assert.equal(response.headers.get("retry-after"), "60")
  assert.equal(response.headers.get("set-cookie"), null)
  assert.deepEqual(await response.json(), { error: "Too many guest sessions. Try again later." })
})

test("returns a valid guest token issued by the engine", async (t) => {
  const guestId = "guest:from-engine"
  const token = signGuestToken(SECRET, guestId)
  t.mock.method(globalThis, "fetch", async () => Response.json({ token }))
  const response = await POST(request)
  assert.equal(response.status, 200)
  assert.equal(response.headers.get("x-guest-mint-source"), "engine")
  assert.ok(response.headers.get("set-cookie")?.startsWith(`chat_langchain_guest=${token};`))
  assert.deepEqual(await response.json(), { guestId, token })
})

test("renews a valid existing guest without contacting the engine", async (t) => {
  const guestId = "guest:returning"
  const token = signGuestToken(SECRET, guestId, Date.now() - 20 * 60 * 60 * 1000)
  setCached(token)
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response(null, { status: 503 }))
  const response = await POST(request)
  assert.equal(fetch.mock.callCount(), 0)
  assert.equal(response.status, 200)
  assert.equal(response.headers.get("x-guest-mint-source"), "renewed")
  const renewed = await response.json()
  assert.equal(renewed.guestId, guestId)
  assert.notEqual(renewed.token, token)
})
