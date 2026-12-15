"""Link validation tool for checking URL validity before including in responses."""

import asyncio
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urlparse, urlunparse

import httpx
from langchain.tools import tool

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10.0
MAX_REDIRECTS = 5
USER_AGENT = "LangChain-LinkChecker/1.0"
CONTENT_CHECK_BYTES = 8192  # Only read first 8KB for soft 404 detection

# Domains known to have soft 404s (return 200 with "not found" content)
SOFT_404_DOMAINS = {
    "docs.langchain.com",
    "python.langchain.com",
    "js.langchain.com",
    "support.langchain.com",
}

# Simple in-memory cache
_cache: dict[str, "LinkCheckResult"] = {}


@dataclass
class LinkCheckResult:
    """Result of checking a single URL."""

    url: str
    valid: bool
    status_code: int | None = None
    error: str | None = None
    final_url: str | None = None
    operational_failure: bool = False


def _is_valid_url(url: str) -> bool:
    """Check if a string is a valid URL format."""
    try:
        result = urlparse(url)
        return all(
            [
                result.scheme in ("http", "https"),
                result.netloc,
                result.hostname != "docs.docs.langchain.com",
            ]
        )
    except Exception:
        return False


def _canonicalize_docs_url(url: str) -> str:
    """Normalize recognized documentation aliases and narrowly scoped host typos."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    path = parsed.path
    if host in {"docs.langsmith.com", "docs.langsmith"}:
        if path != "/langsmith" and not path.startswith("/langsmith/"):
            path = "/langsmith" + (path if path.startswith("/") else "/" + path)
    elif host == "docs.link":
        if not path.startswith(
            ("/oss/", "/langsmith/", "/langgraph-platform/", "/labs/")
        ):
            return url
    elif host != "docs.langgraph.com":
        match = re.fullmatch(r"docs\.([a-z0-9-]+)\.com", host)
        if not match or host == "docs.langchain.com":
            return url
        label = match[1]
        target = "langchain"
        if abs(len(label) - len(target)) > 2:
            return url
        previous = list(range(len(target) + 1))
        for i, char in enumerate(label, 1):
            current = [i]
            for j, expected in enumerate(target, 1):
                current.append(
                    min(
                        current[-1] + 1,
                        previous[j] + 1,
                        previous[j - 1] + (char != expected),
                    )
                )
            previous = current
        if previous[-1] > 2:
            return url
    return urlunparse(
        parsed._replace(scheme="https", netloc="docs.langchain.com", path=path)
    )


def _is_same_page(url: str, destination: str) -> bool:
    """Allow only page-preserving redirects and explicit public redirectors."""
    requested = urlparse(url)
    final = urlparse(destination)
    if requested.hostname in {"aka.ms", "bit.ly"}:
        return True
    if final.scheme != requested.scheme and not (
        requested.scheme == "http" and final.scheme == "https"
    ):
        return False
    canonical = urlparse(_canonicalize_docs_url(url))
    return (_page_key(final.hostname), _page_key_path(final.path)) in {
        (_page_key(requested.hostname), _page_key_path(requested.path)),
        (_page_key(canonical.hostname), _page_key_path(canonical.path)),
    } and final.port in {requested.port, 443 if final.scheme == "https" else 80}


def _is_sign_in_destination(url: str) -> bool:
    """Recognize known identity providers by hostname and GitHub's login path."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return (
        host
        in {
            "accounts.google.com",
            "login.microsoftonline.com",
            "login.live.com",
            "login.microsoft.com",
        }
        or host.endswith(".auth0.com")
        or (host == "github.com" and parsed.path == "/login")
    )


def _page_key(host: str | None) -> str:
    """Treat a host and its www. form as the same site."""
    host = (host or "").lower()
    return host[4:] if host.startswith("www.") else host


def _page_key_path(path: str) -> str:
    """Ignore spelling-only path changes: trailing slash, case, '_' vs '-'."""
    return path.rstrip("/").lower().replace("_", "-")


def _needs_soft_404_check(url: str) -> bool:
    """Check if URL is from a domain known to have soft 404s."""
    try:
        domain = urlparse(url).netloc.lower()
        return domain in SOFT_404_DOMAINS
    except Exception:
        return False


def _is_soft_404(content: str) -> bool:
    """Detect soft 404 pages that return HTTP 200 but show 'not found' content."""
    if "Article Not Found" in content:
        return True

    title_match = re.search(r"<title>(.*?)</title>", content, re.IGNORECASE)
    if title_match:
        title = title_match.group(1).lower()
        if any(phrase in title for phrase in ["not found", "404", "page not found"]):
            return True
    return False


def _is_nxdomain(error: BaseException) -> bool:
    """Identify definite 'this hostname does not exist' answers.

    Temporary resolver failures (EAI_AGAIN) and refused or timed-out connections stay
    operational failures, so a flaky network never strips good links.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, socket.gaierror) and current.errno in (
            socket.EAI_NONAME,
            getattr(socket, "EAI_NODATA", socket.EAI_NONAME),
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _resolver_is_healthy() -> bool:
    """Check whether a known-good host resolves."""
    try:
        socket.getaddrinfo("docs.langchain.com", 443)
        return True
    except OSError:
        return False


class BlockedDestination(Exception):
    """The link points at a non-public address, so it is never requested."""


def _is_public_ip(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.scope_id is not None or ip.is_site_local:
            return False
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def _resolve_public_addresses(request: httpx.Request) -> list[str]:
    """Resolve the request once and reject all answers if any address is non-public."""
    host = request.url.raw_host.decode("ascii")
    port = request.url.port
    if port is None:
        port = 443 if request.url.scheme == "https" else 80
    try:
        addresses = [str(ipaddress.ip_address(host))]
    except ValueError:
        try:
            async with asyncio.timeout(
                request.extensions.get("timeout", {}).get("connect")
            ):
                records = await asyncio.get_running_loop().getaddrinfo(
                    host, port, type=socket.SOCK_STREAM
                )
        except TimeoutError as exc:
            raise httpx.ConnectTimeout("DNS lookup timed out", request=request) from exc
        except OSError as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        addresses = [record[4][0] for record in records]
    if not addresses or not all(_is_public_ip(address) for address in addresses):
        raise BlockedDestination(host)
    return list(dict.fromkeys(addresses))


class _PublicAddressTransport(httpx.AsyncHTTPTransport):
    """Dial validated IPs without changing the HTTP or TLS server identity."""

    def __init__(self) -> None:
        super().__init__(
            http2=False,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=0),
            trust_env=False,
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Pin each request, without pooling TLS sessions across named origins."""
        if request.url.scheme not in ("http", "https"):
            raise httpx.UnsupportedProtocol("Only HTTP and HTTPS are supported")
        addresses = iter(await _resolve_public_addresses(request))
        address = next(addresses)
        headers = httpx.Headers(request.headers)
        headers["Connection"] = "close"
        extensions = {
            **request.extensions,
            "sni_hostname": request.url.raw_host.decode("ascii"),
        }
        while True:
            pinned_request = httpx.Request(
                request.method,
                request.url.copy_with(host=address),
                headers=headers,
                stream=request.stream,
                extensions=extensions,
            )
            try:
                return await super().handle_async_request(pinned_request)
            except httpx.ConnectError:
                next_address = next(addresses, None)
                if next_address is None:
                    raise
                address = next_address


async def _check_single_url(
    client: httpx.AsyncClient,
    url: str,
    timeout: float,
) -> LinkCheckResult:
    """Check a single URL for validity."""
    # Check cache first
    if url in _cache:
        return _cache[url]

    if not _is_valid_url(url):
        result = LinkCheckResult(url=url, valid=False, error="Invalid URL format")
        _cache[url] = result
        return result

    try:
        needs_content_check = _needs_soft_404_check(url)

        if needs_content_check:
            # Stream response, only read first chunk for soft 404 detection
            async with client.stream(
                "GET", url, timeout=timeout, follow_redirects=True
            ) as response:
                final_url = str(response.url) if str(response.url) != url else None
                if not (
                    _is_same_page(url, str(response.url))
                    or _is_sign_in_destination(str(response.url))
                ):
                    result = LinkCheckResult(
                        url=url,
                        valid=False,
                        status_code=response.status_code,
                        final_url=final_url,
                        error="Redirected to a different page",
                    )
                    _cache[url] = result
                    return result
                is_valid = (
                    200 <= response.status_code < 400
                    or response.status_code in (401, 403, 405)
                )

                if is_valid and response.status_code == 200:
                    content = ""
                    async for chunk in response.aiter_text():
                        content += chunk
                        if len(content) >= CONTENT_CHECK_BYTES:
                            break

                    if _is_soft_404(content):
                        result = LinkCheckResult(
                            url=url,
                            valid=False,
                            status_code=200,
                            final_url=final_url,
                            error="Soft 404: Page shows 'not found' content",
                        )
                        _cache[url] = result
                        return result

                result = LinkCheckResult(
                    url=url,
                    valid=is_valid,
                    status_code=response.status_code,
                    final_url=final_url,
                    error=None if is_valid else f"HTTP {response.status_code}",
                )
        else:
            # Use HEAD for non-langchain domains (much faster)
            response = await client.head(url, timeout=timeout, follow_redirects=True)

            # Some servers don't support HEAD, fall back to GET
            if response.status_code == 405:
                response = await client.get(url, timeout=timeout, follow_redirects=True)

            final_url = str(response.url) if str(response.url) != url else None
            if not (
                _is_same_page(url, str(response.url))
                or _is_sign_in_destination(str(response.url))
            ):
                result = LinkCheckResult(
                    url=url,
                    valid=False,
                    status_code=response.status_code,
                    final_url=final_url,
                    error="Redirected to a different page",
                )
                _cache[url] = result
                return result
            is_valid = 200 <= response.status_code < 400 or response.status_code in (
                401,
                403,
                405,
            )

            result = LinkCheckResult(
                url=url,
                valid=is_valid,
                status_code=response.status_code,
                final_url=final_url,
                error=None if is_valid else f"HTTP {response.status_code}",
            )

        _cache[url] = result
        return result

    except BlockedDestination:
        result = LinkCheckResult(
            url=url,
            valid=False,
            error="Destination is not a public address",
            operational_failure=False,
        )
    except httpx.TimeoutException:
        result = LinkCheckResult(
            url=url, valid=False, error="Request timed out", operational_failure=True
        )
    except httpx.TooManyRedirects:
        result = LinkCheckResult(
            url=url, valid=False, error="Too many redirects", operational_failure=True
        )
    except httpx.ConnectError as e:
        if _is_nxdomain(e) and await asyncio.to_thread(_resolver_is_healthy):
            # The hostname itself does not exist (for example an invented docs domain).
            result = LinkCheckResult(
                url=url,
                valid=False,
                error="Hostname does not exist",
                operational_failure=False,
            )
            _cache[url] = result
            return result
        result = LinkCheckResult(
            url=url,
            valid=False,
            error=f"Connection failed: {str(e)[:50]}",
            operational_failure=True,
        )
    except Exception as e:
        logger.warning(f"Error checking URL {url}: {e}")
        result = LinkCheckResult(
            url=url,
            valid=False,
            error=f"Error: {str(e)[:50]}",
            operational_failure=True,
        )

    return result


def _public_link_client() -> httpx.AsyncClient:
    """Build a direct client with public-address pinning for every request."""
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        max_redirects=MAX_REDIRECTS,
        transport=_PublicAddressTransport(),
        trust_env=False,
    )


async def _check_urls_async(urls: list[str], timeout: float) -> list[LinkCheckResult]:
    """Check multiple URLs concurrently."""
    async with _public_link_client() as client:
        tasks = [_check_single_url(client, url, timeout) for url in urls]
        return list(await asyncio.gather(*tasks))


def _format_results(results: list[LinkCheckResult]) -> str:
    """Format check results into readable output."""
    if not results:
        return "No URLs to check."

    valid = [r for r in results if r.valid]
    invalid = [r for r in results if not r.valid]

    lines = [f"Link Check Results: {len(valid)}/{len(results)} valid\n"]

    if invalid:
        lines.append("Invalid links:")
        lines.extend(f"  - {r.url}: {r.error}" for r in invalid)
        lines.append("")

    if valid:
        lines.append("Valid links:")
        for r in valid:
            suffix = f" (→ {r.final_url})" if r.final_url else ""
            lines.append(f"  - {r.url}{suffix}")

    return "\n".join(lines)


@tool
async def check_links(urls: list[str], timeout: float = DEFAULT_TIMEOUT) -> str:
    """Check if URLs are valid and accessible before including them in a response.

    Args:
        urls: List of URLs to validate.
        timeout: Timeout per request in seconds (default: 10).

    Returns:
        Formatted results showing which URLs are valid/invalid with details.
    """
    if not urls:
        return "No URLs provided to check."

    # Deduplicate while preserving order
    seen = set()
    unique_urls = [u for u in urls if not (u in seen or seen.add(u))]

    results = await _check_urls_async(unique_urls, timeout)
    return _format_results(results)
