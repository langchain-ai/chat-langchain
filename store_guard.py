"""Close the deployment's long-term store to end users.

The managed identity auth only fences off its reserved store tables; every other
namespace is readable, writable and deletable by any authenticated caller,
guests included (found during the Nov 17, 2026 probe). Chat LangChain itself
never uses the store, so end users (guests and signed-in website users) get 403
on every store action. Studio / local-dev principals keep their access.

managed-deepagents >= 0.11 calls ``_assert_store_access(value)`` without the
caller, so the guard wraps the store handler ``_scope_store(ctx, value)``
instead. ``build_managed_auth`` looks ``_scope_store`` up when it builds the
auth object, so ``install_store_guard()`` must run at import time of the
identity module (before the server builds auth).
"""

from __future__ import annotations

from typing import Any

from managed_deepagents import _identity_auth as _ia

_INSTALLED = False
_ORIGINAL_SCOPE_STORE = _ia._scope_store


def _deny_end_users(user: Any) -> None:
    if _ia._is_unscoped_principal(user):
        return
    service_user = getattr(_ia, "IDENTITY_LINKS_SERVICE_USER", None)
    if service_user is not None and _ia._field(user, "mda_user_id") == service_user:
        return
    raise _ia._http_exception(
        _ia.ManagedAuthError(403, "store access is not available on this deployment")
    )


async def _guarded_scope_store(ctx: Any, value: dict[str, Any]) -> None:
    await _ORIGINAL_SCOPE_STORE(ctx, value)  # keeps the managed reserved-table check
    _deny_end_users(ctx.user)


def install_store_guard() -> None:
    """Swap in the stricter store handler once, before auth is built."""
    global _INSTALLED
    if _INSTALLED:
        return
    _ia._scope_store = _guarded_scope_store
    _INSTALLED = True
