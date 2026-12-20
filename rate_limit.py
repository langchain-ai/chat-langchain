"""Per-replica rate limits for public callers.

Nothing capped guest traffic before (Nov 17, 2026): one guest pass fired 60
runs in four minutes, and a probe rotated 151 guest ids, each minted for free
at ``POST /identity/guest``. Two cheap fences, kept in memory per replica:

* guest pass minting, per client IP (loose: the docs embed mints through
  its own server-side proxy at ui-patterns.langchain.com, so every new docs
  reader shares a few Vercel egress IPs. At 20 per 10 min that cap turned
  away ~54 real readers in 2 hours on Nov 17; real mint volume is ~100 per
  10 min across all of them);
* new runs, per end-user id (guests and signed-in website users).

Real traffic Nov 14-16 peaked at 5 runs/min and 18 runs/10 min for one id, so
the run limits sit well above any real user. Studio, local dev and managed
service principals are never limited.
"""

from __future__ import annotations

import ipaddress
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping
from typing import Any
from uuid import UUID, uuid5

from managed_deepagents import _identity_auth as _ia

from src.middleware.ingress_guards_middleware import sanitize_images


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class SlidingWindowLimiter:
    """Allow at most ``limit`` hits per ``window`` seconds for each key."""

    def __init__(self, rules: list[tuple[int, float]], max_keys: int = 50_000) -> None:
        self.rules = rules
        self.horizon = max(window for _, window in rules)
        self.max_keys = max_keys
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, now: float | None = None) -> float | None:
        """Record a hit; return ``None`` when allowed, else seconds to wait."""
        current = time.monotonic() if now is None else now
        with self._lock:
            if len(self._hits) > self.max_keys:
                self._prune(current)
            hits = self._hits[key]
            while hits and hits[0] <= current - self.horizon:
                hits.popleft()
            for limit, window in self.rules:
                recent = [t for t in hits if t > current - window]
                if len(recent) >= limit:
                    return max(1.0, recent[0] + window - current)
            hits.append(current)
            return None

    def _prune(self, current: float) -> None:
        for key in list(self._hits):
            hits = self._hits[key]
            while hits and hits[0] <= current - self.horizon:
                hits.popleft()
            if not hits:
                del self._hits[key]


GUEST_MINTS = SlidingWindowLimiter([(_env_int("GUEST_MINTS_PER_10MIN_PER_IP", 300), 600.0)])
RUNS = SlidingWindowLimiter(
    [
        (_env_int("RUNS_PER_MIN_PER_USER", 10), 60.0),
        (_env_int("RUNS_PER_10MIN_PER_USER", 40), 600.0),
    ]
)


def _is_internal(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved


def client_ip(headers: Mapping[str, str], fallback: str | None) -> str:
    """Rightmost public hop in ``X-Forwarded-For``.

    The platform's load balancer appends the real client address, then internal
    proxies append their own private hops (seen on a preview, Nov 17:
    ``<client>, 172.22.x.x``). Anything to the left of the client address is
    whatever the caller sent, so reading the first hop would let anyone pick
    their own key.
    """
    hops = [hop.strip() for hop in (headers.get("x-forwarded-for") or "").split(",") if hop.strip()]
    for hop in reversed(hops):
        if not _is_internal(hop):
            return hop
    return (headers.get("x-real-ip") or "").strip() or (fallback or "unknown")


FORWARD_IP_HEADER = "x-guest-client-ip"
FORWARD_SIG_HEADER = "x-guest-client-sig"
FORWARD_MAX_AGE_SECONDS = 120


def sign_forwarded_ip(secret: str, ip: str, ts: int) -> str:
    """HMAC the website's mint proxy puts on the client IP it forwards."""
    import hashlib
    import hmac

    return hmac.new(secret.encode(), f"{ip}.{ts}".encode(), hashlib.sha256).hexdigest()


def forwarded_client_ip(headers: Mapping[str, str], secret: str, now: float | None = None) -> str | None:
    """Client IP vouched for by the website's ``/api/auth/guest`` proxy.

    chat.langchain.com mints guest passes server-side (Vercel), so every mint
    reaches us from Vercel's egress IPs. The proxy forwards the visitor's IP as
    ``x-guest-client-ip: <ip>`` with ``x-guest-client-sig: <ts>.<hmac>`` keyed by
    the shared guest secret; only a valid, fresh signature is trusted, so a
    direct caller can't pick its own key.
    """
    import hmac

    ip = (headers.get(FORWARD_IP_HEADER) or "").strip()
    sig = (headers.get(FORWARD_SIG_HEADER) or "").strip()
    if not ip or not sig or "." not in sig or not secret:
        return None
    ts_raw, mac = sig.split(".", 1)
    try:
        ts = int(ts_raw)
        ipaddress.ip_address(ip)
    except ValueError:
        return None
    current = time.time() if now is None else now
    if abs(current - ts) > FORWARD_MAX_AGE_SECONDS:
        return None
    if not hmac.compare_digest(mac, sign_forwarded_ip(secret, ip, ts)):
        return None
    return ip


def _is_limited_user(user: Any) -> bool:
    if _ia._is_unscoped_principal(user):
        return False
    if _ia._field(user, "mda_user_id") == getattr(_ia, "IDENTITY_LINKS_SERVICE_USER", None):
        return False
    if _ia._channel_conversation_owner_key(user) is not None:
        return False
    return True


_ORIGINAL_SCOPE_THREADS = _ia._scope_threads
_INSTALLED = False

_DOCS_GRAPH = "docs-agent"
# Match Agent Server's graph namespace without importing its runtime.
# Custom assistant IDs can be retargeted between authorization and run creation.
_DOCS_ASSISTANT_ID = uuid5(UUID("6ba7b821-9dad-11d1-80b4-00c04fd430c8"), _DOCS_GRAPH)


def _targets_docs_lead(value: Any) -> bool:
    target = _ia._field(value, "assistant_id")
    if target == _DOCS_GRAPH:
        return True
    try:
        return UUID(str(target)) == _DOCS_ASSISTANT_ID
    except ValueError:
        return False


def _run_webhook(value: Any) -> Any:
    """The caller-set ``webhook`` on a run-create payload (top level or in ``kwargs``)."""
    if not isinstance(value, dict):
        return None
    kwargs = value.get("kwargs")
    if isinstance(kwargs, dict) and kwargs.get("webhook"):
        return kwargs.get("webhook")
    return value.get("webhook") or None


MAX_RECURSION_LIMIT = 1000  # the web app sends 250; the platform default is 1000


def _clamp_recursion_limit(value: Any) -> None:
    """Cap a caller-set ``config.recursion_limit`` (Dec 5 audit: guests could send 100000)."""
    if not isinstance(value, dict):
        return
    kwargs = value.get("kwargs")
    config = kwargs.get("config") if isinstance(kwargs, dict) else None
    if not isinstance(config, dict):
        return
    limit = config.get("recursion_limit")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        return
    if limit > MAX_RECURSION_LIMIT:
        config["recursion_limit"] = MAX_RECURSION_LIMIT


ALLOWED_INPUT_KEYS = frozenset({"messages"})  # all the web app and docs embed send


def _strip_caller_state(value: Any) -> list[str]:
    """Keep only ``messages`` in a run's input; drop caller-set state updates.

    Dec 8 probes set graph state through run input (``skills_metadata``,
    ``pinned_skills``, ``files``, ``jump_to``, a legacy ``input`` key); caller
    ``skills_metadata`` text was rendered into the system prompt's skills block.
    ``command.update`` / ``command.goto`` write state the same way. Returns the
    dropped key names (for logging/tests).
    """
    if not isinstance(value, dict):
        return []
    kwargs = value.get("kwargs")
    if not isinstance(kwargs, dict):
        return []
    dropped: list[str] = []
    run_input = kwargs.get("input")
    if isinstance(run_input, dict):
        for key in [k for k in run_input if k not in ALLOWED_INPUT_KEYS]:
            run_input.pop(key, None)
            dropped.append(key)
    command = kwargs.get("command")
    if isinstance(command, dict):
        for key in ("update", "goto"):
            if command.get(key) is not None:
                command.pop(key, None)
                dropped.append(f"command.{key}")
    return dropped


def _sanitize_run_images(value: Any) -> None:
    kwargs = _ia._field(value, "kwargs")
    run_input = _ia._field(kwargs, "input")
    if not isinstance(run_input, dict):
        return
    messages = run_input.get("messages")
    if isinstance(messages, dict):
        messages = [messages]
    if not isinstance(messages, list):
        return
    for index, message in enumerate(messages):
        if isinstance(message, dict):
            fields = (
                message.get("kwargs")
                if message.get("type") == "constructor"
                else message
            )
            if isinstance(fields, dict) and "content" in fields:
                fields["content"] = sanitize_images(fields["content"])
        elif isinstance(message, list) and len(message) == 2:
            messages[index] = [message[0], sanitize_images(message[1])]


async def _limited_scope_threads(ctx: Any, value: Any) -> Any:
    # Chat LangChain never uses run webhooks. The platform lets any caller set
    # one, and the server then POSTs to that URL from inside the cluster
    # (Dec 5 probes reached kubernetes.default.svc and 10.0.0.1). Reject runs
    # that carry one, for every caller, before anything is stored or queued.
    if ctx.action == "create_run" and _run_webhook(value):
        raise _ia._http_exception(_ia.ManagedAuthError(422, "Run webhooks are not supported."))
    if ctx.action == "create_run":
        if not _ia._is_unscoped_principal(ctx.user) and not _targets_docs_lead(value):
            raise _ia._http_exception(
                _ia.ManagedAuthError(403, "Only docs-agent runs are permitted.")
            )
        _clamp_recursion_limit(value)
        _strip_caller_state(value)
    result = await _ORIGINAL_SCOPE_THREADS(ctx, value)
    if ctx.action == "create_run" and _is_limited_user(ctx.user):
        key = _ia._thread_owner_key(ctx.user)
        if key:
            wait = RUNS.hit(key)
            if wait is not None:
                raise _ia._http_exception(
                    _ia.ManagedAuthError(429, f"Too many requests. Try again in {int(wait)}s.")
                )
    if ctx.action == "create_run":
        _sanitize_run_images(value)
    return result


def install_run_limit() -> None:
    """Swap in the rate-limited threads handler before ``build_managed_auth`` runs.

    The generated auth module imports ``identity`` (which calls this) and then
    calls ``build_managed_auth``, which registers ``_scope_threads`` by name.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    _ia._scope_threads = _limited_scope_threads
    _INSTALLED = True
