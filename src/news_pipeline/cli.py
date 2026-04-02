"""CLI entrypoint for the news pipeline."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Optional

import typer
from rich.console import Console

from news_pipeline.config import get_settings

app = typer.Typer(
    name="news-pipeline",
    help="Local-first news aggregation and bias analysis pipeline.",
    no_args_is_help=True,
)
console = Console()

DateOption = Annotated[
    Optional[str],
    typer.Option("--date", "-d", help="Target date (YYYY-MM-DD). Defaults to today."),
]


def _resolve_date(value: str | None) -> date:
    """Parse a YYYY-MM-DD string or return today."""
    if value is None:
        return date.today()
    try:
        return date.fromisoformat(value)
    except ValueError:
        console.print(f"[red]Invalid date format:[/red] {value!r}  (expected YYYY-MM-DD)")
        raise typer.Exit(1)


LimitOption = Annotated[
    Optional[int],
    typer.Option("--limit", "-n", help="Max sources to crawl (overrides CRAWL_MAX_SOURCES). 0 = all."),
]

WorkersOption = Annotated[
    Optional[int],
    typer.Option("--workers", "-w", help="Number of LLM workers (overrides LLM_CONCURRENCY)."),
]


@app.command()
def crawl(limit: LimitOption = None) -> None:
    """Phase 1: Crawl news sources and store raw markdown."""
    from news_pipeline.crawler import crawl as run_crawl

    settings = get_settings()
    if limit is not None:
        settings.crawl_max_sources = limit
    console.print("[bold]Phase 1: Stealth Crawl[/bold]\n")
    stats = run_crawl(settings)
    console.print(f"\n[green]Crawl complete:[/green] {stats}")


@app.command()
def extract(target_date: DateOption = None, workers: WorkersOption = None) -> None:
    """Phase 2: Extract structured data from raw articles via LLM."""
    from news_pipeline.extractor import extract as run_extract

    settings = get_settings()
    if workers is not None:
        settings.llm_concurrency = workers
    day = _resolve_date(target_date)
    console.print(f"[bold]Phase 2: Structured Extraction[/bold] [dim]({day})[/dim]\n")
    stats = run_extract(settings, target_date=day)
    console.print(f"\n[green]Extraction complete:[/green] {stats}")


@app.command()
def synthesize(target_date: DateOption = None, workers: WorkersOption = None) -> None:
    """Phase 3: Generate daily synthesis report."""
    from news_pipeline.synthesizer import synthesize as run_synthesize
    from news_pipeline.report import save_report
    from news_pipeline.db import get_connection, init_db, get_daily_report, get_processed_articles_for_date
    from news_pipeline.models import DailyGlobalReport

    import json

    settings = get_settings()
    if workers is not None:
        settings.llm_concurrency = workers
    day = _resolve_date(target_date)
    console.print(f"[bold]Phase 3: Daily Synthesis[/bold] [dim]({day})[/dim]\n")
    stats = run_synthesize(settings, target_date=day)

    if stats.get("articles_processed", 0) > 0 and "error" not in stats:
        conn = get_connection(settings)
        init_db(conn)
        row = get_daily_report(conn, day)
        if row:
            report = DailyGlobalReport(
                report_date=day,
                major_themes=json.loads(row["major_themes"]),
                bias_analysis=row["bias_analysis"],
                source_map=json.loads(row["source_map"]),
            )
            # Fetch article data for rich report rendering
            articles = get_processed_articles_for_date(conn, day)
            path = save_report(report, articles=articles)
            console.print(f"  [green]Markdown report saved to:[/green] {path}")
        conn.close()

    console.print(f"\n[green]Synthesis complete:[/green] {stats}")


@app.command()
def run(target_date: DateOption = None, limit: LimitOption = None, workers: WorkersOption = None) -> None:
    """Run all 3 phases (crawl+extract in parallel, then synthesize)."""
    import asyncio as _asyncio
    from news_pipeline.crawler import run_crawler
    from news_pipeline.extractor import run_extractor

    settings = get_settings()
    if limit is not None:
        settings.crawl_max_sources = limit
    if workers is not None:
        settings.llm_concurrency = workers
    day = _resolve_date(target_date)

    console.print("[bold cyan]═══ News Pipeline — Full Run ═══[/bold cyan]\n")
    console.print("[bold]Phases 1 & 2: Crawl + Extract (parallel)[/bold]\n")

    async def _crawl_and_extract():
        crawl_done = _asyncio.Event()

        async def _crawl_then_signal():
            stats = await run_crawler(settings)
            crawl_done.set()
            return stats

        crawl_stats, extract_stats = await _asyncio.gather(
            _crawl_then_signal(),
            run_extractor(settings, target_date=day, crawl_done=crawl_done),
        )
        return crawl_stats, extract_stats

    crawl_stats, extract_stats = _asyncio.run(_crawl_and_extract())
    console.print(f"\n[green]Crawl:[/green] {crawl_stats}")
    console.print(f"[green]Extract:[/green] {extract_stats}")

    console.print()
    synthesize(target_date=target_date, workers=workers)
    console.print("\n[bold green]═══ All phases complete ═══[/bold green]")


@app.command()
def status(target_date: DateOption = None) -> None:
    """Show pipeline status for a given date."""
    from news_pipeline.db import get_connection, init_db, get_pipeline_status
    from news_pipeline.report import render_status_table

    settings = get_settings()
    day = _resolve_date(target_date)
    conn = get_connection(settings)
    init_db(conn)
    stats = get_pipeline_status(conn, day)
    conn.close()

    console.print(render_status_table(stats))


@app.command()
def retry(target_date: DateOption = None) -> None:
    """Reset failed articles to pending so they can be re-extracted."""
    from news_pipeline.db import get_connection, init_db

    settings = get_settings()
    day = _resolve_date(target_date)
    conn = get_connection(settings)
    init_db(conn)
    cursor = conn.execute(
        "UPDATE raw_articles SET status = 'pending' WHERE status = 'failed' AND crawl_date = ?",
        (day.isoformat(),),
    )
    conn.commit()
    count = cursor.rowcount
    conn.close()

    if count:
        console.print(f"[green]Reset {count} failed article(s) to pending for {day}.[/green]")
    else:
        console.print(f"[yellow]No failed articles to reset for {day}.[/yellow]")


if __name__ == "__main__":
    app()
