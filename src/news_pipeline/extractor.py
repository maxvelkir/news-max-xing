"""Phase 2 – PydanticAI agent that extracts structured data from raw articles."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date

from pydantic_ai import Agent
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from rich.console import Console

from news_pipeline.config import Settings
from news_pipeline.db import (
    get_connection,
    get_pending_articles,
    init_db,
    insert_processed_article,
    update_article_status,
)
from news_pipeline.models import BiasLabel, StoryDetail
from news_pipeline.observability import init_logfire, log_extraction_result

console = Console()

_TAG = "[bold blue]\\[LLM][/bold blue]"


def _log(msg: str) -> None:
    """Print an extractor log line with phase tag."""
    console.print(f"{_TAG} {msg}")

BIAS_RUBRIC = """\
You are a news analysis expert. Given a news article in markdown format and its source URL,
extract structured information.

BIAS RUBRIC — Classify the article's political bias using these linguistic markers:

- LEFT: Emphasizes systemic inequality, uses terms like "marginalized," "corporate greed,"
  "social justice." Frames government intervention positively. Highlights identity politics.
- CENTER-LEFT: Acknowledges inequality but uses measured language. Supports regulation
  with caveats. Uses "evidence-based," "progressive," "inclusive."
- CENTER: Dry, factual reporting. Minimal adjectives. Balanced quotes from multiple sides.
  Uses "officials say," "according to." Does not editorialize.
- CENTER-RIGHT: Emphasizes individual responsibility, economic freedom. Uses "taxpayer,"
  "fiscal responsibility," "market-driven." Skeptical of regulation.
- RIGHT: Strong emphasis on tradition, national sovereignty, security. Uses "patriotic,"
  "radical left," "freedom." Frames government intervention negatively.

ANALYSIS INSTRUCTIONS:
- Look for emotionally charged adjectives vs. dry reporting
- Note source selection bias (who is quoted, who is not)
- Examine framing of actors (hero/villain dynamics)
- Consider what is emphasized vs. buried in the article
- If the article is not in English, still analyze it in its original language but provide
  the translated_title in English
- bias_label MUST be exactly one of: "Left", "Center-Left", "Center", "Center-Right", "Right"
- core_facts MUST be a list of 3-7 short strings
- original_language MUST be an ISO 639-1 code (e.g. "en", "fr", "de", "es", "ar")

Return EXACTLY the structured format requested."""


def create_extractor_agent(settings: Settings) -> Agent:
    """Build a PydanticAI agent wired to the local Ollama model."""
    provider = OllamaProvider(base_url=settings.ollama_base_url)
    model = OpenAIChatModel(settings.ollama_model, provider=provider)
    return Agent(
        model=model,
        system_prompt=BIAS_RUBRIC,
        output_type=StoryDetail,
        retries=1,
    )


async def extract_single(agent: Agent, raw_markdown: str, source_url: str) -> StoryDetail:
    """Run the extraction agent on a single article and return structured data."""
    user_prompt = f"Source URL: {source_url}\n\nArticle Content:\n{raw_markdown[:8000]}"
    result = await agent.run(user_prompt)
    return result.output


_POLL_INTERVAL = 3  # seconds between DB polls in streaming mode


async def run_extractor(
    settings: Settings,
    target_date: date | None = None,
    *,
    crawl_done: asyncio.Event | None = None,
) -> dict:
    """Process pending articles for the given date through the extraction agent.

    If *crawl_done* is provided, the extractor runs in **streaming mode**: it
    polls the DB for new pending articles until the event is set AND no more
    pending articles remain.  Without *crawl_done* it does a single pass (the
    original behaviour used by ``extract`` CLI command).
    """
    init_logfire(settings)
    conn = get_connection(settings)
    init_db(conn)

    day = target_date or date.today()
    agent = create_extractor_agent(settings)
    concurrency = settings.llm_concurrency
    sem = asyncio.Semaphore(concurrency)
    db_lock = asyncio.Lock()

    total = 0
    processed = 0
    failed = 0
    seen_ids: set[int] = set()
    active_tasks: set[asyncio.Task] = set()

    _log(
        f"[bold blue]Waiting for articles "
        f"(model={settings.ollama_model}, workers={concurrency})…[/bold blue]"
    )

    async def _process(article: dict) -> None:
        """Extract a single article."""
        nonlocal processed, failed, total
        article_id = article["id"]
        url = article["url"]
        raw_markdown = article["raw_markdown"]
        word_count = len(raw_markdown.split())

        async with sem:
            async with db_lock:
                total += 1
                idx = total
            _log(f"  [{idx}] {url}  [dim]({word_count:,} words)[/dim]")

            try:
                t0 = time.monotonic()
                detail = await extract_single(agent, raw_markdown, url)
                elapsed = time.monotonic() - t0

                async with db_lock:
                    insert_processed_article(
                        conn,
                        raw_article_id=article_id,
                        original_language=detail.original_language,
                        translated_title=detail.translated_title,
                        core_facts=detail.core_facts,
                        bias_label=detail.bias_label.value,
                        bias_justification=detail.bias_justification,
                    )
                    update_article_status(conn, article_id, "processed")
                    processed += 1

                _log(
                    f"    [green]✓[/green] {detail.translated_title} "
                    f"[dim][{detail.bias_label.value} | {detail.original_language} | {elapsed:.1f}s][/dim]"
                )
                log_extraction_result(article_id, True, bias_label=detail.bias_label.value)

            except UnexpectedModelBehavior as exc:
                reason = exc.message
                if exc.body:
                    snippet = exc.body[:300].replace("\n", " ")
                    reason += f" | model returned: {snippet}"
                async with db_lock:
                    update_article_status(conn, article_id, "failed", fail_reason=reason)
                    failed += 1
                _log(f"    [red]✗ Validation failed:[/red] {exc.message}")
                if exc.body:
                    _log(f"      [dim]Model returned: {exc.body[:300].replace(chr(10), ' ')}…[/dim]")
                log_extraction_result(article_id, False, error=reason)

            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                async with db_lock:
                    update_article_status(conn, article_id, "failed", fail_reason=reason)
                    failed += 1
                _log(f"    [red]✗ Error:[/red] {reason}")
                log_extraction_result(article_id, False, error=reason)

    def _fetch_new_articles() -> list[dict]:
        """Get pending articles we haven't already dispatched."""
        rows = get_pending_articles(conn, day)
        return [r for r in rows if r["id"] not in seen_ids]

    streaming = crawl_done is not None

    if streaming:
        # Streaming mode: poll for new articles until crawl is done + queue drained
        while True:
            new_articles = _fetch_new_articles()
            for article in new_articles:
                seen_ids.add(article["id"])
                task = asyncio.create_task(_process(article))
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)

            if crawl_done.is_set() and not new_articles and not active_tasks:
                break

            await asyncio.sleep(_POLL_INTERVAL)

        # Wait for any stragglers
        if active_tasks:
            await asyncio.gather(*active_tasks)
    else:
        # Single-pass mode (standalone `extract` command)
        articles = _fetch_new_articles()
        if not articles:
            _log("[yellow]No pending articles to process.[/yellow]")
            conn.close()
            return {"total": 0, "processed": 0, "failed": 0}

        _log(f"[bold blue]Processing {len(articles)} pending articles…[/bold blue]")
        for article in articles:
            seen_ids.add(article["id"])
        await asyncio.gather(*[_process(a) for a in articles])

    conn.close()

    _log(
        f"\n[bold]Done:[/bold] {processed} processed, {failed} failed out of {total} total."
    )
    if failed:
        _log(
            f"[yellow]Tip: Re-run 'extract' to retry failed articles "
            f"(reset them first with 'news-pipeline retry').[/yellow]"
        )
    return {"total": total, "processed": processed, "failed": failed}


def extract(settings: Settings, target_date: date | None = None) -> dict:
    """Synchronous entry-point for the extraction phase."""
    return asyncio.run(run_extractor(settings, target_date=target_date))
