"""Tool for fetching live pricing information from langchain.com/pricing."""

import logging
import re
import threading
import time

import httpx
from langchain.tools import tool

logger = logging.getLogger(__name__)

PRICING_URL = "https://www.langchain.com/pricing"
TIMEOUT = 15.0
USER_AGENT = "LangChain-SupportAgent/1.0"

# In-process TTL cache. The pricing page changes a handful of times per year,
# so a 1-hour TTL is well within the freshness budget. Per-process means each
# replica refetches independently — fine, the page is cheap to fetch and
# refetching once an hour per replica is negligible load on langchain.com.
_CACHE_TTL_SECONDS = 3600
_cache_lock = threading.Lock()
_cached_text: str | None = None
_cached_at: float = 0.0


def _extract_text(html: str) -> str:
    """Strip HTML tags and collapse whitespace."""
    text = re.sub(
        r"<script\b[^>]*>[\s\S]*?</script\b[^>]*>",
        "",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"<style\b[^>]*>[\s\S]*?</style\b[^>]*>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def _fetch_pricing_uncached() -> str:
    """Fetch and parse the live pricing page. Raises on failure."""
    async with httpx.AsyncClient(
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        response = await client.get(PRICING_URL, timeout=TIMEOUT)
        response.raise_for_status()
        return _extract_text(response.text)


@tool
async def fetch_langchain_pricing() -> str:
    """Fetch live plan prices/types, seats, plan quotas (traces, Fleet runs, deployments), and pay-as-you-go rates from https://www.langchain.com/pricing; never guess current prices from memory. Plan numbers alone need no docs search. For card, payment method, or upgrade requirements, search and read feature and billing docs, in parallel with this tool when also checking allowances. Answer yes or no only if a source explicitly settles activation for that feature and plan. If sources only cover sign-up, allowances, or other features, report any confirmed allowance, say the activation requirement is unspecified, and refer the user to Settings > Billing or https://support.langchain.com. For feature behavior or existence involving pricing or costs (model pricing maps/model price maps, cost tracking, token costs on traces, usage-limit configuration, billing settings), use langchainDocs_search_docs_by_lang_chain and read relevant pages with langchainDocs_query_docs_filesystem_docs_by_lang_chain before answering from docs, including short feature-name follow-ups. If plan or rate information is also needed, search docs and call this tool in parallel. The pricing page, a docs-root listing, and previous answers cannot establish feature existence; if docs do not settle it, say what you could not verify rather than denying the feature."""
    global _cached_text, _cached_at

    # Fast path: return cached text if it's still fresh. The lock here is
    # only protecting the read of two related fields, not the network call.
    with _cache_lock:
        if (
            _cached_text is not None
            and (time.monotonic() - _cached_at) < _CACHE_TTL_SECONDS
        ):
            return _cached_text

    # Slow path: fetch outside the lock so concurrent requests don't serialize
    # on the network call. Multiple concurrent misses will all fetch and the
    # last writer wins, which is fine — the values are equivalent and the
    # extra fetches only happen at cache expiry.
    try:
        text = await _fetch_pricing_uncached()
    except httpx.TimeoutException:
        # On failure, fall back to stale cache if we have one — better than
        # telling the user "go check the website" when we have a 1-hour-old copy.
        with _cache_lock:
            if _cached_text is not None:
                logger.warning("Pricing fetch timed out, returning stale cached copy")
                return _cached_text
        return f"Error: Request to {PRICING_URL} timed out. Direct the user to {PRICING_URL} for current pricing."
    except httpx.HTTPStatusError as e:
        with _cache_lock:
            if _cached_text is not None:
                logger.warning(
                    f"Pricing fetch returned HTTP {e.response.status_code}, returning stale cached copy"
                )
                return _cached_text
        return f"Error: {PRICING_URL} returned HTTP {e.response.status_code}. Direct the user to {PRICING_URL} for current pricing."
    except Exception as e:
        logger.warning(f"Failed to fetch pricing page: {e}")
        with _cache_lock:
            if _cached_text is not None:
                return _cached_text
        return f"Error: Could not fetch pricing information. Direct the user to {PRICING_URL} for current pricing."

    with _cache_lock:
        _cached_text = text
        _cached_at = time.monotonic()
    return text
