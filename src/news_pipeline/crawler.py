"""Phase 1 stealth web crawler using Crawl4AI."""
from __future__ import annotations

import asyncio
import random
import re
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from rich.console import Console

from news_pipeline.config import Settings
from news_pipeline.db import get_connection, init_db, insert_raw_article
from news_pipeline.observability import init_logfire, log_crawl_result

console = Console()

# Phase tag for log output
_TAG = "[bold magenta]\\[CRAWL][/bold magenta]"


def _log(msg: str) -> None:
    """Print a crawler log line with phase tag."""
    console.print(f"{_TAG} {msg}")

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:134.0) Gecko/20100101 Firefox/134.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.5; rv:134.0) Gecko/20100101 Firefox/134.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
]

# URL path segments that almost never lead to articles
_SKIP_PATTERNS = re.compile(
    r"/(login|signup|register|subscribe|account|privacy|terms|cookie|contact|about|faq|help|search|tag|category|author|advertis|newsletter|podcast|video|live|rss|feed|print|share|comment)(/|$)",
    re.IGNORECASE,
)

MIN_ARTICLE_WORDS = 200


def read_sources(settings: Settings) -> list[str]:
    """Read source URLs from the sources file, skipping comments and blanks."""
    path = settings.sources_file
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    urls: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            urls.append(stripped)
    return urls


def _extract_article_links(result, source_url: str, max_links: int) -> list[str]:
    """Extract plausible article links from a crawl result.

    Heuristics:
    - Same domain as source
    - Path has at least 2 segments (e.g. /news/some-article)
    - Not a skip-pattern URL (login, tags, etc.)
    - Deduplicated
    """
    source_parsed = urlparse(source_url)
    source_domain = source_parsed.netloc.lower()
    seen: set[str] = set()
    article_urls: list[str] = []

    # result.links is {"internal": [...], "external": [...]}
    internal_links = result.links.get("internal", []) if result.links else []

    for link_info in internal_links:
        href = link_info.get("href", "")
        if not href:
            continue

        full_url = urljoin(source_url, href)
        parsed = urlparse(full_url)

        # Must be same domain
        if parsed.netloc.lower() != source_domain:
            continue

        # Must be http(s)
        if parsed.scheme not in ("http", "https"):
            continue

        # Normalize: strip fragment and trailing slash
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        if clean_url in seen or clean_url == source_url.rstrip("/"):
            continue

        # Path must have depth (at least /section/slug)
        path_parts = [p for p in parsed.path.split("/") if p]
        if len(path_parts) < 2:
            continue

        # Skip non-article pages
        if _SKIP_PATTERNS.search(parsed.path):
            continue

        seen.add(clean_url)
        article_urls.append(clean_url)

        if len(article_urls) >= max_links:
            break

    return article_urls


async def _crawl_and_store(
    crawler: AsyncWebCrawler,
    url: str,
    semaphore: asyncio.Semaphore,
    settings: Settings,
    conn,
    label: str = "",
) -> bool:
    """Crawl a single URL with rate-limiting and store if it has enough content."""
    async with semaphore:
        delay = random.uniform(settings.crawl_delay_min, settings.crawl_delay_max)
        await asyncio.sleep(delay)

        try:
            crawl_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
            result = await crawler.arun(url=url, config=crawl_config)

            if not result.success:
                _log(
                    f"    [red]✗[/red] {label}{url}  (status: {result.status_code})"
                )
                log_crawl_result(url, False, status_code=getattr(result, "status_code", None))
                return False

            markdown = result.markdown or ""
            word_count = len(markdown.split())

            if word_count < MIN_ARTICLE_WORDS:
                _log(
                    f"    [dim]⊘ {label}{url}  (too short: {word_count} words, skipped)[/dim]"
                )
                return False

            title = None
            if result.metadata:
                title = result.metadata.get("title")

            metadata = {
                "title": title,
                "word_count": word_count,
                "url": url,
            }

            today = datetime.now(timezone.utc).date()
            insert_raw_article(
                conn,
                url=url,
                crawl_date=today,
                raw_markdown=markdown,
                metadata=metadata,
            )
            _log(
                f"    [green]✓[/green] {label}{url}  ({word_count:,} words)"
            )
            log_crawl_result(url, True)
            return True

        except Exception as exc:  # noqa: BLE001
            _log(f"    [red]✗[/red] {label}{url}  (error: {exc})")
            log_crawl_result(url, False, error=str(exc))
            return False


async def crawl_source(
    crawler: AsyncWebCrawler,
    source_url: str,
    semaphore: asyncio.Semaphore,
    settings: Settings,
    conn,
) -> dict:
    """Crawl a source homepage then follow up to N article links (depth 1)."""
    _log(f"\n  [bold]{source_url}[/bold]")

    stats = {"homepage": False, "articles_found": 0, "articles_saved": 0}

    # Step 1: Crawl the homepage to extract article links
    async with semaphore:
        delay = random.uniform(settings.crawl_delay_min, settings.crawl_delay_max)
        await asyncio.sleep(delay)

        try:
            crawl_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
            result = await crawler.arun(url=source_url, config=crawl_config)
        except Exception as exc:
            _log(f"    [red]✗[/red] Homepage failed: {exc}")
            log_crawl_result(source_url, False, error=str(exc))
            return stats

    if not result.success:
        _log(f"    [red]✗[/red] Homepage failed (status: {result.status_code})")
        log_crawl_result(source_url, False, status_code=getattr(result, "status_code", None))
        return stats

    stats["homepage"] = True
    article_links = _extract_article_links(result, source_url, settings.crawl_max_articles)
    stats["articles_found"] = len(article_links)

    if not article_links:
        # No article links found — store the homepage itself as fallback
        markdown = result.markdown or ""
        word_count = len(markdown.split())
        if word_count >= MIN_ARTICLE_WORDS:
            today = datetime.now(timezone.utc).date()
            title = result.metadata.get("title") if result.metadata else None
            insert_raw_article(
                conn,
                url=source_url,
                crawl_date=today,
                raw_markdown=markdown,
                metadata={"title": title, "word_count": word_count, "url": source_url},
            )
            _log(f"    [yellow]⚠[/yellow] No article links found, stored homepage ({word_count:,} words)")
            stats["articles_saved"] = 1
        else:
            _log(f"    [yellow]⚠[/yellow] No article links found and homepage too short")
        return stats

    _log(f"    [dim]Found {len(article_links)} article links, crawling…[/dim]")

    # Step 2: Crawl each article link
    for article_url in article_links:
        saved = await _crawl_and_store(
            crawler, article_url, semaphore, settings, conn, label="📄 ",
        )
        if saved:
            stats["articles_saved"] += 1

    return stats


async def run_crawler(settings: Settings) -> dict:
    """Crawl all sources and their article pages."""
    init_logfire(settings)
    urls = read_sources(settings)
    if not urls:
        _log("[yellow]No source URLs found.[/yellow]")
        return {"sources": 0, "articles_saved": 0, "articles_found": 0}

    if settings.crawl_max_sources > 0:
        urls = urls[: settings.crawl_max_sources]

    conn = get_connection(settings)
    init_db(conn)

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        user_agent=random.choice(USER_AGENTS),
    )
    semaphore = asyncio.Semaphore(settings.crawl_concurrency)

    _log(
        f"[bold cyan]Crawling {len(urls)} sources "
        f"(concurrency={settings.crawl_concurrency}, "
        f"max {settings.crawl_max_articles} articles/source)…[/bold cyan]"
    )

    total_saved = 0
    total_found = 0
    sources_ok = 0

    async with AsyncWebCrawler(config=browser_config) as crawler:
        for source_url in urls:
            stats = await crawl_source(crawler, source_url, semaphore, settings, conn)
            if stats["homepage"]:
                sources_ok += 1
            total_found += stats["articles_found"]
            total_saved += stats["articles_saved"]

    conn.close()

    _log(
        f"\n[bold]Done:[/bold] {sources_ok}/{len(urls)} sources reached, "
        f"{total_saved} articles saved (from {total_found} links found)."
    )

    return {
        "sources": len(urls),
        "sources_ok": sources_ok,
        "articles_found": total_found,
        "articles_saved": total_saved,
    }


def crawl(settings: Settings) -> dict:
    """Synchronous entry-point for the crawler."""
    return asyncio.run(run_crawler(settings))
