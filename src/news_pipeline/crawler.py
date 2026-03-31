"""Phase 1 stealth web crawler using Crawl4AI."""
from __future__ import annotations

import asyncio
import random
from datetime import date, timezone, datetime

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from rich.console import Console

from news_pipeline.config import Settings
from news_pipeline.db import get_connection, init_db, insert_raw_article
from news_pipeline.observability import init_logfire, log_crawl_result

console = Console()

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


async def crawl_single_url(
    crawler: AsyncWebCrawler,
    url: str,
    semaphore: asyncio.Semaphore,
    settings: Settings,
    conn,
) -> bool:
    """Crawl a single URL with rate-limiting and store the result."""
    async with semaphore:
        delay = random.uniform(settings.crawl_delay_min, settings.crawl_delay_max)
        await asyncio.sleep(delay)

        try:
            crawl_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
            result = await crawler.arun(url=url, config=crawl_config)

            if result.success:
                markdown = result.markdown or ""
                word_count = len(markdown.split())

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
                console.print(
                    f"  [green]✓[/green] {url}  ({word_count:,} words)"
                )
                log_crawl_result(url, True)
                return True

            console.print(
                f"  [red]✗[/red] {url}  (status: {result.status_code})"
            )
            log_crawl_result(url, False, status_code=result.status_code if hasattr(result, 'status_code') else None)
            return False

        except Exception as exc:  # noqa: BLE001
            console.print(f"  [red]✗[/red] {url}  (error: {exc})")
            log_crawl_result(url, False, error=str(exc))
            return False


async def run_crawler(settings: Settings) -> dict:
    """Crawl all sources and return stats."""
    init_logfire(settings)
    urls = read_sources(settings)
    if not urls:
        console.print("[yellow]No source URLs found.[/yellow]")
        return {"total": 0, "success": 0, "failed": 0}

    conn = get_connection(settings)
    init_db(conn)

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        user_agent=random.choice(USER_AGENTS),
    )
    semaphore = asyncio.Semaphore(settings.crawl_concurrency)

    console.print(
        f"[bold cyan]Crawling {len(urls)} sources "
        f"(concurrency={settings.crawl_concurrency})…[/bold cyan]"
    )

    async with AsyncWebCrawler(config=browser_config) as crawler:
        tasks = [
            crawl_single_url(crawler, url, semaphore, settings, conn)
            for url in urls
        ]
        results = await asyncio.gather(*tasks)

    conn.close()

    success = sum(1 for r in results if r)
    failed = len(results) - success

    console.print(
        f"[bold]Done:[/bold] {success} succeeded, {failed} failed "
        f"out of {len(results)} total."
    )

    return {"total": len(results), "success": success, "failed": failed}


def crawl(settings: Settings) -> dict:
    """Synchronous entry-point for the crawler."""
    return asyncio.run(run_crawler(settings))
