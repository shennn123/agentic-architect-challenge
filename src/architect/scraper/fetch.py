"""Download a page: plain HTTP first, a headless browser only when that is not enough."""

import time
from collections.abc import Callable
from urllib.parse import urlsplit

import httpx

from architect.common.observability import log_event, timed

USER_AGENT = "architect-summarizer/0.1"
MAX_BYTES = 5_000_000
ATTEMPTS = 3
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_PAGE_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


class FetchError(RuntimeError):
    """The page could not be downloaded."""


class _RetryableError(FetchError):
    pass


def fetch_static(
    url: str, client: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep
) -> str:
    """Return the page HTML. Retries network errors, 429 and 5xx with exponential backoff."""
    _require_http(url)
    own_client = client is None
    client = client or httpx.Client(
        timeout=httpx.Timeout(20, connect=10),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )
    try:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                with timed("fetch_static", attempt=attempt):
                    return _download(url, client)
            except _RetryableError:
                if attempt == ATTEMPTS:
                    raise
                sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")
    finally:
        if own_client:
            client.close()


def _download(url: str, client: httpx.Client) -> str:
    try:
        with client.stream("GET", url) as response:
            if response.status_code in _RETRY_STATUSES:
                raise _RetryableError(f"HTTP {response.status_code}")
            if response.is_error:
                raise FetchError(f"HTTP {response.status_code}")
            content_type = response.headers.get("content-type", "text/html").lower()
            if not content_type.startswith(_PAGE_TYPES):
                raise FetchError(f"Not a web page: {content_type}")
            body = bytearray()
            for part in response.iter_bytes():
                body += part
                if len(body) > MAX_BYTES:
                    raise FetchError(f"The page is larger than {MAX_BYTES:,} bytes")
            return body.decode(response.encoding or "utf-8", errors="replace")
    except httpx.TransportError as exc:
        raise _RetryableError(f"Network error: {type(exc).__name__}") from exc
    except httpx.HTTPError as exc:
        raise FetchError(f"Request failed: {type(exc).__name__}") from exc


def fetch_rendered(url: str, timeout_ms: int = 30_000) -> str:
    """Return the HTML after JavaScript has run, scrolling to load lazy content."""
    _require_http(url)
    from playwright.sync_api import Error, TimeoutError, sync_playwright

    with timed("fetch_rendered"):
        try:
            with sync_playwright() as playwright:
                browser = _launch_browser(playwright)
                try:
                    page = browser.new_page(user_agent=USER_AGENT)
                    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                    for _ in range(5):
                        try:
                            page.wait_for_load_state("networkidle", timeout=3_000)
                        except TimeoutError:
                            log_event("network_never_idle")  # normal for pages that poll
                        height = page.evaluate("document.documentElement.scrollHeight")
                        page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
                        page.wait_for_timeout(300)
                        if page.evaluate("document.documentElement.scrollHeight") == height:
                            break
                    return page.content()
                finally:
                    browser.close()
        except Error as exc:
            raise FetchError(f"Browser rendering failed: {exc.message.splitlines()[0]}") from exc


def _launch_browser(playwright):
    """Use Playwright's Chromium if installed, else the Edge or Chrome already on the machine."""
    from playwright.sync_api import Error

    for channel in (None, "msedge", "chrome"):
        try:
            return playwright.chromium.launch(channel=channel)
        except Error:
            continue
    raise FetchError("No browser found. Run: uv run playwright install chromium")


def _require_http(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise FetchError(f"Not a valid http(s) URL: {url}")
